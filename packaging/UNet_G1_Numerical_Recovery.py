"""U-Net G1 numerical diagnosis and native BF16 recovery, version 1."""

import contextlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_training as full
import pilot_data
import training_state as training
from e01_full_checkpoints import Checkpoints


VERSION = "unet-g1-bf16-v1"
RUN = "full-e01-unet-base32-s2026"
NOTEBOOK_ID = __import__("os").getenv("IRSTD_UNET_NOTEBOOK_ID", "")
WORK = Path("/content/irstd-e01-unet-production-v121")
ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")
PACKAGE = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
COMPANION = "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb"
G1 = "f4fa94a702a44b37b48f473f67de5a9b"
G1_SHA = "fbe29598dbd96903499d274c115c9e69cc955b1d0352a57bf87a8f1641ab9032"
ORIGINAL_ATTEMPT = "2f5a5a307c0349bc9c7960c90f9fb86d"
BASE_RUN = full.FullRun


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def tensors(value):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)


def tensor_stats(tensor):
    array = tensor.detach()
    keep = torch.isfinite(array)
    nonfinite = int((~keep).sum().item())
    finite = array[keep] if nonfinite else array
    return {"dtype": str(array.dtype), "shape": list(array.shape), "nonfinite": nonfinite,
            "min": float(finite.min()) if finite.numel() else None,
            "max": float(finite.max()) if finite.numel() else None}


class FirstNonfinite(TorchDispatchMode):
    def __init__(self, modules):
        self.modules, self.first = modules, None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        initializes = not func._schema.name.startswith(("aten::empty", "aten::new_empty", "aten::resize_"))
        if self.first is None and initializes:
            for output in tensors(result):
                if not torch.isfinite(output.detach()).all().item():
                    self.first = {"operation": str(func), "module": self.modules[-1] if self.modules else None,
                                  "output": tensor_stats(output),
                                  "inputs": [tensor_stats(t) for t in tensors((args, kwargs))][:6]}
                    break
        return result


def check_fp32_state(model, optimizer):
    values = list(tensors(list(model.parameters()))) + list(tensors(list(model.buffers())))
    values += [value for state in optimizer.state.values() for key, value in state.items()
               if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")]
    if any(value.dtype != torch.float32 for value in values):
        raise FloatingPointError("Recovery requires FP32 parameters, buffers and AdamW moments.")
    peaks = torch._foreach_norm([value.detach() for value in values], float("inf"))
    if not torch.isfinite(torch.stack(peaks)).all().item():
        raise FloatingPointError("Nonfinite U-Net parameters or AdamW moments after update.")


def terms_at(kernels, model, batch, device, precision, pin, weight):
    image, target, valid = (batch[key].to(device, non_blocking=pin) for key in ("image", "target", "valid_mask"))
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
        logits = model(image)
    with torch.autocast(device.type, enabled=False):
        terms = kernels["segmentation_loss"](logits, target, valid, pos_weight=weight)
    return logits, {"bce_loss": terms["bce"], "dice_loss": terms["dice"]}


def comparison(kernels, model, batch, device, config):
    modules = []
    handles = []
    for name, layer in model.named_modules():
        if name and not list(layer.children()):
            handles.append(layer.register_forward_pre_hook(lambda _, args, name=name: modules.append(name)))
            handles.append(layer.register_forward_hook(lambda *_: modules.pop() and None))
    report = {}
    try:
        for precision in ("fp16", "bf16", "fp32"):
            trace = FirstNonfinite(modules)
            with torch.no_grad(), trace:
                logits, terms = terms_at(kernels, model, batch, device, precision, False, config["pos_weight"])
            report[precision] = {"first": trace.first, "logits": tensor_stats(logits),
                                 "loss": {key: tensor_stats(value) for key, value in terms.items()}}
    finally:
        for handle in handles:
            handle.remove()
    return report


class RecoveryRun(BASE_RUN):
    """Use the pinned cursor and checkpoint schema with an inactive legacy scaler record."""

    def __init__(self, model, optimizer, scheduler, scaler, device, config, *args, **kwargs):
        super().__init__(model, optimizer, scheduler, scaler, device, config | {"amp": False}, *args, **kwargs)
        self.config = config
        self.retired_scaler = None
        self.interval = 300

    def restore(self, saved):
        self.retired_scaler = saved["scaler"]
        super().restore(saved)
        self.interval = 300 if not self.state["completed_epoch"] else 900

    def start_epoch(self, epoch):
        super().start_epoch(epoch)
        self.interval = 300 if epoch == 1 else 900

    def save(self, *, improved=False):
        require(self.retired_scaler, "The inactive FP16 scaler provenance is absent.")
        check_fp32_state(self.model, self.optimizer)
        scaler = self.scaler
        self.scaler = SimpleNamespace(state_dict=lambda: self.retired_scaler)
        try:
            return super().save(improved=improved)
        finally:
            self.scaler = scaler


def bind_kernels(kernels, precision, report_failure, *, all_activations=False):
    original_terms = kernels["segmentation_training_terms"]
    original_total = kernels["update_segmentation_totals"]
    original_optimizer = kernels["create_optimizer"]
    original_update = kernels["apply_accumulated_gradients"]
    sample = {}
    tracked_model, hooks, activation_checks = None, [], []

    def finiteness(_, args, output):
        for value in tensors(output):
            low, high = torch.aminmax(value.detach())
            activation_checks.extend((low, high))

    def terms(model, batch, device, amp, pin, *, pos_weight):
        nonlocal tracked_model
        if not model.training:
            return original_terms(model, batch, device, False, pin, pos_weight=pos_weight) if precision == "bf16" else original_terms(
                model, batch, device, amp, pin, pos_weight=pos_weight)
        sample.update(model=model, batch=batch, device=device)
        if all_activations and tracked_model is not model:
            for handle in hooks:
                handle.remove()
            hooks[:] = [layer.register_forward_hook(finiteness) for layer in model.modules()
                        if not list(layer.children())]
            tracked_model = model
        if precision == "fp16":
            return original_terms(model, batch, device, amp, pin, pos_weight=pos_weight)
        activation_checks.clear()
        outputs, losses = terms_at(kernels, model, batch, device, "bf16", pin, pos_weight)
        low, high = torch.aminmax(outputs.detach())
        if not torch.isfinite(torch.stack([low, high, *activation_checks])).all().item():
            error = FloatingPointError("Nonfinite BF16 U-Net activation or logit.")
            report_failure(sample, error)
            raise error
        return outputs, losses

    def update_total(*args):
        try:
            return original_total(*args)
        except FloatingPointError as error:
            if sample and sample["model"].training:
                report_failure(sample, error)
            raise

    def create_optimizer(model, config):
        return original_optimizer(model, config | {"amp": precision == "fp16"})

    def update(model, optimizer, scaler):
        result = original_update(model, optimizer, scaler)
        if precision == "bf16":
            check_fp32_state(model, optimizer)
        return result

    kernels.update(segmentation_training_terms=terms, update_segmentation_totals=update_total,
                   create_optimizer=create_optimizer, apply_accumulated_gradients=update)


def replay():
    started = time.monotonic()
    deadline = started + min(880, 0.75 / 2.73 * 3600)
    job = WORK / "diagnostics" / f"{VERSION}-{uuid.uuid4().hex[:10]}"
    job.mkdir(parents=True, exist_ok=False)
    evidence = {"version": VERSION, "worker_sha256": training.manifest_digest(__file__),
                "status": "FAIL", "source": None, "scientific_optimizer_updates": 0}
    print(f"DIAGNOSTIC_DIR {job}", flush=True)
    from google.auth import default
    from google.auth.transport.requests import AuthorizedSession

    project = WORK / "packages" / PACKAGE
    mounted = ROOT / "runs" / RUN / "manual" / "checkpoints"
    manifest = json.loads((project / "PACKAGE_MANIFEST.json").read_bytes())
    launch.package_tree(project, manifest)
    manual.check_mount(ROOT)
    info = launch.environment(gpu=True, strict=True)
    require(production.runtime_gpu(info) == "l4" and torch.cuda.is_bf16_supported(including_emulation=False),
            "Replay requires the connected L4 with native BF16 support.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    roles, role_manifest = cache.frozen_roles(project)
    receipt = json.loads(cache.receipt_path(CACHE).read_bytes())
    require(receipt["roles_sha256"] == full.protocol.fingerprint(roles)
            and receipt["archive_sha256"] == cache.ARCHIVE_SHA256, "The verified allowlist receipt differs.")
    cred, _ = default(scopes=["https://www.googleapis.com/auth/drive"])
    with AuthorizedSession(cred, max_refresh_attempts=0) as http:
        writer = production.DriveWriter(http, NOTEBOOK_ID)
        _, _, values = writer.read()
        owner = manual.read_record(mounted / "full_run.json")
        head = f"1:{G1}:{owner['uuid']}"
        require(values.get(production.HEAD_KEY) == head
                and values.get(production.WRITER_KEY) == f"{ORIGINAL_ATTEMPT}:released",
                "The canonical released writer or G1 watermark changed.")
        reader = Checkpoints(mounted, owner["identity"], emit)
        reader.owner = owner
        records = reader.read_records()
        refs = [ref for record in records for ref in record["refs"].values() if ref["id"] == G1]
        require(refs and all(ref == refs[0] for ref in refs) and refs[0]["sha256"] == G1_SHA, "G1 journal mismatch.")
        ref = refs[0]
        source = reader.load(ref)
        identity = owner["identity"]
        require(source["epoch"] == 1 and source["cursor"]["samples"] == source["global_optimizer_step"] == 0
                and identity["manifest"] == role_manifest, "The G1 cursor or role lineage differs.")
        evidence["source"] = ref
        evidence["source_identity_sha256"] = owner["identity_sha256"]
        evidence["runtime"] = source["e01_operational_runtime"]
        evidence["runtime_id"] = launch.runtime_id()
        emit("source_verified", source=ref, epoch=1, samples=0, optimizer_step=0)
        val_rows = full.protocol.authorized_records(roles, "full_epoch_selection")
        width = lambda row: int(row["image_width"])
        val_indices = [next(i for i, row in enumerate(val_rows) if width(row) == w) for w in (720, 934, 992)]
        train_rows = full.protocol.authorized_records(roles, "full_train")
        settings = {"run_id": RUN, "stage": "Full", "experiment": "E01", "environment": "Colab",
                    "authorize_training": True, "full_authorization": RUN, "resume": "required",
                    "seed": 2026, "preprocessing": "IR", "physical_batch_size": 1, "accumulation_steps": 4,
                    "max_epochs": 12, "full_execution": {
                        "run_id": RUN, "approval": "Disposable G1 replay only", "mode": "continue",
                        "initial_epochs": identity["config"]["initial_epochs"], "initial_reviewed": [],
                        "no_feasible_reviewed": [], "pause_after_epoch": 12, "validation_amp": False,
                        "benchmark_review": identity["config"]["benchmark_review"],
                        "precision_review": identity["config"]["precision_review"]}}
        notebook = project / "notebooks" / "05_UNet.ipynb"
        original_kernels = full.notebook_kernels

        try:
            for precision, stop in (("fp16", 4400), ("bf16", 5000)):
                if precision == "bf16":
                    failed = evidence.get("failure")
                    require(failed and failed["comparison"]["fp16"]["first"]
                            and all(failed["comparison"][mode]["first"] is None for mode in ("bf16", "fp32")),
                            "FP16 failure was not isolated to an operation repaired by BF16 and FP32.")
                branch = job / precision
                branch.mkdir()
                active = {}
                durations = []

                class DiagnosticStore(Checkpoints):
                    def save(self, state, *, improved=False):
                        if precision == "bf16":
                            state = state | {"unet_recovery": {"version": VERSION, "precision": "bf16",
                                                              "source": ref, "scaler_active": False}}
                        return super().save(state, improved=improved)

                def local_emit(event, **fields):
                    if event == "checkpoint_verified":
                        durations.append(fields["total_s"])
                    if event in {"resume", "progress", "checkpoint_verified", "amp_overflow"}:
                        emit(event, precision=precision, **fields)

                class Managed:
                    emit = staticmethod(local_emit)

                    @contextlib.contextmanager
                    def checkpoints(self, local, current, execution):
                        require(current == identity, "The pinned replay initialization or runtime identity differs from G1.")
                        store = DiagnosticStore(local, current, local_emit)
                        store.backend.initialize()
                        training.write_json(local / "full_run.json", owner)
                        record = next(record for record in records if record["sequence"] == 1)
                        store.backend.publish(record | {"record_sha256": full.protocol.fingerprint(record)})
                        shutil.copyfile(reader.backend.payload(ref), store.backend.payload(ref))
                        yield store

                    def pause_request(self):
                        run = active["run"]
                        if time.monotonic() >= deadline:
                            return "diagnostic_time_limit"
                        if run.cursor["samples"] >= stop:
                            return "diagnostic_sample_limit"
                        return None

                    def finish(self, *_):
                        pass

                def failure(sample, error):
                    run = active["run"]
                    batch = sample["batch"]
                    meta = batch["metadata"][0]
                    group_start = run.cursor["samples"]
                    offset = next(index for index, item in enumerate(active["window"]) if item is batch)
                    record = {"precision": precision, "zero_based": group_start + offset,
                              "sample": meta["image_id"], "resolution": list(meta["original_shape"]),
                              "flip": meta["flipped"], "optimizer_step": run.state["global_optimizer_step"],
                              "optimizer_attempts": run.state["optimizer_attempts"], "scaler": run.scaler.state_dict(),
                              "error": str(error)}
                    path = job / f"{precision}-failure.pt"
                    torch.save({"model": run.model.state_dict(), "optimizer": run.optimizer.state_dict(),
                                "scheduler": run.scheduler.state_dict(), "scaler": run.scaler.state_dict(),
                                "rng": training.rng_state(cuda=True), "metadata": record,
                                "batch": batch, "plan_sha256": run.state["plan"]["sha256"]}, path)
                    record["artifact"] = str(path)
                    record["inputs"] = {key: tensor_stats(batch[key]) for key in ("image", "target")}
                    record["valid_pixels"] = int(batch["valid_mask"].sum())
                    record["comparison"] = comparison(run.kernels, run.model, batch, run.device, run.config)
                    evidence["failure" if precision == "fp16" else "recovery_failure"] = record
                    emit("first_failure", **record)

                def patch_kernels(*args):
                    kernels, *rest = original_kernels(*args)
                    bind_kernels(kernels, precision, failure, all_activations=precision == "bf16")
                    return (kernels, *rest)

                class DiagnosticRun(RecoveryRun if precision == "bf16" else BASE_RUN):
                    def before_window(self, window, **fields):
                        active["window"] = window
                        return super().before_window(window, **fields)

                    def fit(self, execution, *, new, finalize_only=False):
                        require(not new, "Diagnostic scratch execution is blocked.")
                        active["run"] = self
                        self.store.open(new=False, verify_state=self.restore)
                        check_fp32_state(self.model, self.optimizer)
                        self.phase_started = stamp = time.monotonic()
                        try:
                            self.kernels["train_epoch"](self.model, self.loader(optimize=True), self.optimizer,
                                                        self.scaler, self.device, self.config, full=self)
                        except full.PauseAtBoundary:
                            pass
                        train_wall = time.monotonic() - stamp
                        profile = self.cursor["train_profile"]
                        if precision == "bf16":
                            require(self.cursor["samples"] >= 5000 and self.cursor["overflows"] == 0
                                    and self.cursor["updates"] == self.cursor["groups"], "BF16 missed its sample or update target.")
                            widths = sorted({width(train_rows[index]) for index in self.state["plan"]["indices"][:stop]})
                            require(widths == [720, 934, 992], "Unexpected native training widths.")
                            cursor = self.cursor["samples"]
                            expected = self.store.source
                            restored = self.store.open(new=False, verify_state=self.restore)
                            require(self.store.source == expected and self.cursor["samples"] == cursor
                                    and restored["unet_recovery"]["precision"] == "bf16", "Disposable resume differed.")
                            next_index = self.state["plan"]["indices"][cursor]
                            next_batch = next(iter(self.loader(optimize=True)))
                            require(next_batch["metadata"][0]["image_id"] == self.data["train_ids"][next_index]
                                    and next_batch["metadata"][0]["flipped"] == self.state["plan"]["flips"][cursor],
                                    "The next real frame or flip differs after checkpoint restoration.")
                            require(not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
                                    and self.config["validation_amp"] is False, "Validation precision was not FP32.")
                            self.pause_request = lambda: "diagnostic_time_limit" if time.monotonic() >= deadline else None
                            loader = torch.utils.data.DataLoader(
                                [self.data["val_sample"](i, False) for i in val_indices], batch_size=1,
                                collate_fn=self.kernels["collate_segmentation"])
                            losses, _, validation = self.kernels["validate_epoch"](
                                self.model, loader, self.device, self.config, full=self)
                            require(validation["val_images"] == len(val_indices)
                                    and all(np.isfinite(value) for value in losses.values()), "FP32 validation did not pass.")
                            evidence["acceptance"] = {"samples": cursor, "updates": self.cursor["updates"],
                                "overflows": self.cursor["overflows"], "widths": widths,
                                "train_fps": cursor / max(0.001, train_wall - sum(durations)),
                                "train_peak_allocated_bytes": profile["train_peak_allocated_bytes"],
                                "train_peak_reserved_bytes": profile["train_peak_reserved_bytes"],
                                "validation_fps": validation["val_images_per_second"],
                                "validation_frames": validation["val_images"], "validation_precision": "fp32_no_tf32",
                                "checkpoint": expected, "checkpoint_seconds": durations,
                                "next_sample": next_batch["metadata"][0]["image_id"]}
                            emit("acceptance_pass", **evidence["acceptance"])
                        return self.export("Paused", "diagnostic_complete")

                full.notebook_kernels = patch_kernels
                full.FullRun = DiagnosticRun
                try:
                    full.run_worker(settings, {"project_root": project, "manifest": project / cache.PARENT,
                                               "full_dataset_root": CACHE, "output_root": branch / "output",
                                               "checkpoint_root": branch / "checkpoints"},
                                    {"environment": "Colab"}, notebook, "unet", "disposable", managed=Managed())
                except FloatingPointError:
                    if precision != "fp16" or "failure" not in evidence:
                        raise
                finally:
                    active.clear()
                    full.FullRun, full.notebook_kernels = BASE_RUN, original_kernels
                    torch.cuda.empty_cache()
            evidence["status"] = "PASS"
        except Exception as error:
            evidence["blocker"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            evidence["diagnostic_seconds"] = time.monotonic() - started
            evidence["estimated_cu"] = evidence["diagnostic_seconds"] * 2.73 / 3600
            _, _, final = writer.read()
            unchanged = all(final.get(key) == values.get(key) for key in (production.HEAD_KEY, production.WRITER_KEY))
            evidence["source_unchanged"] = unchanged
            training.write_json(job / "evidence.json", evidence)
            if unchanged and evidence["status"] == "PASS":
                training.write_json(WORK / f"{VERSION}-acceptance.json", evidence)
            emit("diagnostic_complete", status=evidence["status"], path=str(job / "evidence.json"),
                 diagnostic_seconds=evidence["diagnostic_seconds"], estimated_cu=evidence["estimated_cu"],
                 source_unchanged=unchanged)


if __name__ == "__main__":
    replay()
