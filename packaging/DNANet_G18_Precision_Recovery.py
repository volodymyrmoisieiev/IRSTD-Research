"""Hardware and checkpoint operations for the existing DNANet G18 lineage."""
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import islice
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from uuid import uuid4

import google.auth
from google.auth.transport.requests import AuthorizedSession
import numpy as np
import torch

from drive_conditional import DriveWriteError, property_values
import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_protocol as protocol
import e01_full_training as full
import pilot_data
import training_state as training


RUN = "full-e01-dnanet-reference-ds-s2026"
OLD_BRANCH = "g12-fusion-conv1-bn1-fp32-v1"
OLD_WRITER, OLD_HEAD = "e01_dnanet_g12_fp32_v1_writer", "e01_dnanet_g12_fp32_v1_head"
OLD_ATTEMPT = "276e528dc75342109d1325ae6b521b8e"
G12_ATTEMPT = "105fa84d320c4fcba45a5063cd19e9ae"
G12 = "ceec1eda215744b3ab0dac4bb7e3189a"
G12_SHA = "f9dd39440a26cc7223060f0818c7a6c5fa6b8e25397ef6f0556b6c80ca070427"
G18 = "4fa4432f98f248d1ac49b8bd22d7eb84"
G18_SHA = "94f3dc95ec7a12b4342bac957bafc106f0cd15bdd5333fcc0117ff1c90f09a29"
G18_IDENTITY = "93f0fb7db1cecde2cd3d50df16c391a1adc63919c38fcd543d7cac896250b5de"
G17 = "d6966e8e4d7a4953b233818c44fe5718"
E1 = "2b1222b58c2348ffb382721f6887b194"
FIRST, LAST, STEP, ATTEMPTS, OVERFLOWS = 24564, 25076, 12900, 12901, 1
CAPS = (3, 5, 8, 12)
SHAPES = {(720, 480), (934, 696), (992, 742)}
POLICY_FLAGS = ("float32_matmul_precision", "cudnn_allow_tf32", "threads", "interop_threads",
                "cudnn_benchmark", "cudnn_deterministic", "deterministic_algorithms",
                "cublas_workspace_config")
CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")
OWNERSHIP_POLL_SECONDS = 60
DRIVE_RETRIES = {"attempts": 9, "max_delay": 64, "retry_after_limit": 64}
FENCE_BACKOFF = (0.2, 0.4, 0.8)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, default=str, allow_nan=False), flush=True)


class AncestorReader(manual.MountedCheckpoints):
    def __init__(self, local, root, *, inherited=None):
        local.mkdir()
        mounted = root / "manual/checkpoints"
        owner = manual.read_record(mounted / "full_run.json")
        super().__init__(local, mounted, owner["identity"], emit)
        self.backend = production.ArchiveGenerations(mounted, root / "epoch_archive", None)
        self.inherited = inherited

    def load(self, reference, path=None):
        if path is None and self.inherited is not None and reference == self.inherited.refs["best.pt"]:
            return self.inherited.load(reference)
        return super().load(reference, path)


def inspect_source(root, scratch, http, *, deadline=None):
    original = root / "runs" / RUN
    old = root / "recovery_branches" / RUN / OLD_BRANCH
    e1_archive = original / "epoch_archive"
    e1_receipt = manual.read_record(e1_archive / f"{E1}.json")
    ancestor = AncestorReader(scratch / "original", original)
    ancestor.open(new=False)
    require(ancestor.source["id"] == G12 and ancestor.source["sha256"] == G12_SHA
            and ancestor.refs["best.pt"] == e1_receipt["checkpoint"] and e1_receipt["epoch"] == 1
            and e1_receipt["identity_sha256"] == ancestor.identity_digest
            and training.manifest_digest(e1_archive / f"{E1}.pt") == e1_receipt["checkpoint"]["sha256"],
            "Original G12 or archived E1 differs.")
    reader = AncestorReader(scratch / "selective", old, inherited=ancestor)
    saved = reader.open(new=False)
    require(reader.identity_digest == G18_IDENTITY
            and manual.read_record(old / "lineage.json") == reader.identity["dnanet_recovery"]
            and reader.source["sequence"] == 18 and reader.source["id"] == G18
            and reader.source["sha256"] == G18_SHA and saved["parent"]["id"] == G17
            and saved["phase"] == "train" and saved["epoch"] == 2 and saved["completed_epoch"] == 1
            and saved["cursor"]["samples"] == FIRST and saved["global_optimizer_step"] == STEP
            and saved["optimizer_attempts"] == ATTEMPTS and saved["overflow_total"] == OVERFLOWS
            and saved["learning_rates"] == [0.001] and saved["scaler"]["scale"] == 4096.0,
            "Selective branch source is not the audited G18.")
    require(manual.read_record(old / "manual/last_attempt.json")["attempt"] == OLD_ATTEMPT,
            "The selective branch attempt changed.")
    expected = {production.WRITER_KEY: f"{G12_ATTEMPT}:released",
                production.HEAD_KEY: f"12:{G12}:{ancestor.owner['uuid']}",
                OLD_WRITER: f"{OLD_ATTEMPT}:released", OLD_HEAD: f"18:{G18}:{reader.owner['uuid']}"}
    _, _, properties = production.DriveWriter(http, production.NOTEBOOK_IDS["dnanet"],
                                               deadline=deadline, **DRIVE_RETRIES).read()
    require(all(properties.get(key) == val for key, val in expected.items()), "A source writer or watermark changed.")
    require(len(saved["optimizer"]["state"]) == 366 and
            all(int(item["step"]) == STEP for item in saved["optimizer"]["state"].values()), "G18 AdamW steps differ.")
    verify_tensors(saved["model"], saved["optimizer"])
    emit("g18_verified", source=reader.source, samples=FIRST, optimizer_step=STEP, optimizer_attempts=ATTEMPTS,
         amp_overflows=OVERFLOWS, old_fp16_scaler=saved["scaler"], e1=e1_receipt["checkpoint"])
    return reader, saved, expected


def verify_tensors(model_state, optimizer_state):
    groups = {}
    for name, tensor in model_state.items():
        if tensor.is_floating_point():
            require(tensor.dtype == torch.float32, f"Non-FP32 model parameter or buffer: {name}.")
            groups.setdefault(tensor.device, []).append(tensor.detach().reshape(-1))
    for state in optimizer_state["state"].values():
        for name in ("step", "exp_avg", "exp_avg_sq"):
            tensor = state[name]
            require(tensor.dtype == torch.float32, f"Non-FP32 AdamW {name} tensor.")
            groups.setdefault(tensor.device, []).append(tensor.detach().reshape(-1))
    require(all(torch.isfinite(torch.cat(parts)).all().item() for parts in groups.values()),
            "Nonfinite FP32 model, buffer or AdamW state.")


def gpu_profile(info):
    name, capability = info["gpu"].lower(), tuple(info["capability"])
    if "rtx pro 6000" in name and "blackwell" in name:
        require(capability == (12, 0), "Unexpected Compute Capability for RTX PRO 6000 Blackwell.")
        return "g4"
    if any(f" {model} " in f" {name.replace('-', ' ')} " for model in ("t4", "l4", "a100")):
        return production.gpu_type(info["gpu"], capability, info["total_vram_bytes"])
    return f"sm-{capability[0]}{capability[1]}:{info['gpu']}"


def select_precision(profile, native_bf16, fp32_approval):
    if native_bf16:
        return "bf16"
    if profile == "t4" and isinstance(fp32_approval, str) and fp32_approval.strip():
        return "fp32"
    raise PermissionError("Native BF16 is unavailable. T4 requires a separate FP32 fallback approval.")


def inspect_gpu(fp32_approval=None, *, probe=True):
    info = launch.environment(gpu=True, strict=True)
    profile = gpu_profile(info)
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    info.update(profile=profile, native_bf16=native_bf16, torch_arch_list=torch.cuda.get_arch_list())
    emit("gpu_detected", **info)
    if not probe:
        return info
    precision = select_precision(profile, native_bf16, fp32_approval)
    device = torch.device("cuda", 0)
    try:
        layer = torch.nn.Conv2d(8, 8, 3, padding=1, device=device)
        image = torch.ones((1, 8, 32, 32), device=device, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            out = layer(image)
        out.float().mean().backward()
        torch.cuda.synchronize(device)
        require(out.dtype == (torch.bfloat16 if precision == "bf16" else torch.float32)
                and torch.isfinite(out).all().item() and torch.isfinite(image.grad).all().item(),
                "CUDA forward/backward or autocast dtype probe failed.")
    except RuntimeError as error:
        raise RuntimeError(f"PyTorch CUDA probe failed on {info['gpu']} with build {info['cuda_build']}, "
                           f"driver {info['driver']} and compiled architectures {info['torch_arch_list']}.") from error
    emit("cuda_probe_pass", profile=profile, precision=precision)
    return info | {"precision": precision}


def checkpoint_ast(value):
    # G18 used Python 3.13's compact dump, which omits empty AST list fields.
    if isinstance(value, ast.AST):
        node_type = type(value)
        fields = [f"{name}={checkpoint_ast(field)}" for name, field in ast.iter_fields(value)
                  if field != [] and not (field is None and getattr(node_type, name, ...) is None)]
        return f"{node_type.__name__}({', '.join(fields)})"
    if isinstance(value, list):
        return f"[{', '.join(map(checkpoint_ast, value))}]"
    return repr(value)


def frozen_kernels(project, saved):
    notebook = project / "notebooks" / launch.NOTEBOOKS["dnanet"]
    kernels, model_name, sample_name, code = full.notebook_kernels(notebook, "dnanet")
    if any(saved["identity"]["code"].get(name) != digest for name, digest in code.items()):
        code = {path.name: protocol.fingerprint(checkpoint_ast(tree))
                for path, tree, _ in full.notebook_selection(notebook, "dnanet")}
    for name in ("e01_full_training.py", "e01_full_checkpoints.py", "e01_full_protocol.py",
                 "e01_full_policy.json", "training_state.py", "pilot_data.py"):
        code[name] = training.manifest_digest(notebook.with_name(name))
    require(code == saved["identity"]["code"], "Frozen notebook or training code fingerprint differs.")
    return kernels, model_name, sample_name


def validate_environment(project, saved, info):
    runtime = saved["e01_operational_runtime"]
    torch.set_float32_matmul_precision(runtime["float32_matmul_precision"])
    torch.backends.cudnn.allow_tf32 = runtime["cudnn_allow_tf32"]
    torch.backends.cudnn.benchmark = runtime["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = runtime["cudnn_deterministic"]
    torch.use_deterministic_algorithms(runtime["deterministic_algorithms"])
    if torch.get_num_threads() != runtime["threads"]:
        torch.set_num_threads(runtime["threads"])
    if torch.get_num_interop_threads() != runtime["interop_threads"]:
        torch.set_num_interop_threads(runtime["interop_threads"])
    device = torch.device("cuda", 0)
    kernels, model_name, sample_name = frozen_kernels(project, saved)
    current = full.runtime_fingerprint({"environment": "Managed"}, device) | {
        "numpy": np.__version__, "opencv": kernels["cv2"].__version__, "pillow": kernels["Image"].__version__,
        "torch_config": torch.__config__.show()}
    require(all(current[key] == runtime[key] for key in POLICY_FLAGS),
            "The frozen deterministic, TF32, thread or cuBLAS workspace policy differs.")
    roles, manifest = cache.frozen_roles(project)
    require(manifest == saved["identity"]["manifest"]
            and saved["plan"] == full.epoch_plan(len(roles["full_train"]), saved["identity"]["config"]["seed"], 2)
            and set(roles) == {"full_train", "full_epoch_selection"},
            "Frozen role fingerprints or saved order/flip plan differ.")
    return info, device, kernels, model_name, sample_name, roles, current


def validation_panel(rows):
    indices = {row["image_id"]: index for index, row in enumerate(rows)}
    panel = {}
    with Path(__file__).with_name("irdst_e01_gpu_benchmark_samples_v1.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["panel"].startswith("val_"):
                continue
            index = indices[row["image_id"]]
            original = rows[index]
            require(row["role"] == "full_epoch_selection" and row["flip"] == "0"
                    and all(row[key] == original[key] for key in ("pixel_sha256", "image_width", "image_height")),
                    "The benchmark panel disagrees with Full Epoch Selection.")
            shape = int(row["image_width"]), int(row["image_height"])
            panel.setdefault(shape, []).append(index)
    require({key: len(value) for key, value in panel.items()} == {
        (720, 480): 12, (934, 696): 4, (992, 742): 4}, "Unexpected frozen Validation benchmark panel.")
    return panel


def make_data(roles, kernels, sample_name, saved, *, panel=None, known_hashes=None):
    require(CACHE.is_dir() and not CACHE.is_symlink(), "Prepare the Full Train and Epoch Selection cache first.")
    local = CACHE.resolve(strict=True)
    receipt = cache.receipt_path(local)
    require(receipt.is_file() and not receipt.is_symlink(), "The prepared cache receipt is missing.")
    evidence = json.loads(receipt.read_text(encoding="utf-8"))
    hashes = evidence["mask_sha256"]
    require(evidence["archive_sha256"] == cache.ARCHIVE_SHA256
            and evidence["roles_sha256"] == protocol.fingerprint(roles)
            and set(hashes) == {r["image_id"] for rows in roles.values() for r in rows}
            and all(hashes.get(key) == digest for key, digest in (known_hashes or {}).items()),
            "Full cache receipt differs from the frozen allowlist.")
    records = {role: protocol.authorized_records(roles, role)
               for role in ("full_train", "full_epoch_selection")}
    allowed = set(hashes)
    if panel is not None:
        allowed = {records["full_train"][i]["image_id"] for i in saved["plan"]["indices"][FIRST:LAST]}
        allowed.update(records["full_epoch_selection"][i]["image_id"] for indices in panel.values() for i in indices)

    def load_allowed(record):
        require(record.image_id in allowed, f"Frame {record.image_id} is outside this worker's allowlist.")
        image_path = protocol.cache_path(local, vars(record), "image_path")
        mask_path = protocol.cache_path(local, vars(record), "mask_path")
        require(training.manifest_digest(mask_path) == hashes[record.image_id],
                f"Mask SHA-256 differs for {record.image_id}.")
        image, mask = (kernels["load_grayscale"](path) for path in (image_path, mask_path))
        shape = (int(record.image_height), int(record.image_width))
        require(image.dtype == np.uint8 and image.shape == mask.shape == shape
                and pilot_data.pixel_digest(image) == record.pixel_sha256
                and int(np.count_nonzero(mask)) == int(record.mask_foreground_pixels),
                f"Allowlisted cache contents differ for {record.image_id}.")
        return image, mask

    kernels["load_final_frame"] = load_allowed

    def sample_for(role, split):
        def sample(index, flip):
            item = kernels[sample_name](SimpleNamespace(**records[role][index]), split,
                                        augment=split == "Train", rng=SimpleNamespace(random=lambda: 0.0 if flip else 1.0))
            for name in ("image", "target", "valid_mask"):
                item[name] = torch.from_numpy(item[name])
            return item
        return sample

    return {"train_size": len(records["full_train"]), "train_ids": [r["image_id"] for r in records["full_train"]],
            "train_sample": sample_for("full_train", "Train"), "val_size": len(records["full_epoch_selection"]),
            "val_sample": sample_for("full_epoch_selection", "Validation")}


def configure_precision(kernels, precision):
    # The pinned runner uses config["amp"] for its FP16 scaler contract. The scoped
    # Train wrapper owns autocast here; the original FP32 loss and evaluation stay intact.
    native_terms = kernels["segmentation_training_terms"]

    def terms(model, batch, device, amp, pin_memory, *, pos_weight):
        if precision == "fp32" or not model.training:
            return native_terms(model, batch, device, False, pin_memory, pos_weight=pos_weight)
        image, target, valid = (batch[key].to(device, non_blocking=pin_memory)
                                for key in ("image", "target", "valid_mask"))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            outputs = model(image)
        with torch.autocast(device.type, enabled=False):
            values = kernels["supervised_segmentation_loss"](outputs, target, valid,
                                                               include_heads=True, pos_weight=pos_weight)
        return outputs, {f"{name}_loss": value for name, value in values.items() if not name.endswith("total")}

    kernels["segmentation_training_terms"] = terms


def branch_name(precision):
    return f"g18-{precision}-v1"


def lineage(reader, saved, precision):
    return {"branch": branch_name(precision), "train_precision": precision,
            "source": reader.source, "parent_identity_sha256": reader.identity_digest,
            "inherited_e1": reader.refs["best.pt"], "worker_sha256": training.manifest_digest(__file__),
            "transition": {"epoch": 2, "cursor": FIRST, "optimizer_step": STEP, "optimizer_attempts": ATTEMPTS,
                           "retired_fp16_scaler": saved["scaler"], "new_scaler": "disabled",
                           "historical_fp16_overflows": OVERFLOWS},
            "loss_precision": "fp32", "validation_precision": "fp32", "optimizer_precision": "fp32"}


class BranchWriter(production.DriveWriter):
    def __init__(self, http, fixed, precision, *, poll_deadline=None, **transport_options):
        options = DRIVE_RETRIES | transport_options
        file_id = production.NOTEBOOK_IDS["dnanet"]
        super().__init__(http, file_id, **options)
        self.transition = production.ConditionalDriveFile(http, file_id,
                                                          **(options | {"attempts": 1, "delegate_rate_limits": True}))
        self.poll_deadline = poll_deadline
        self.pause_reason = None
        self.fixed = fixed
        self.expected = None
        self.keys = {production.WRITER_KEY: f"e01_dnanet_g18_{precision}_v1_writer",
                     production.HEAD_KEY: f"e01_dnanet_g18_{precision}_v1_head"}
        alternate = "fp32" if precision == "bf16" else "bf16"
        self.alternate = (f"e01_dnanet_g18_{alternate}_v1_writer", f"e01_dnanet_g18_{alternate}_v1_head")

    def scoped(self, values):
        require(all(values.get(k) == v for k, v in self.fixed.items()), "A preserved source writer or watermark changed.")
        require(not any(values.get(k) for k in self.alternate),
                "The alternate precision already has a production lineage. Reconcile its latest head before switching.")
        return values | {k: values.get(v) for k, v in self.keys.items()}

    @staticmethod
    def fence(values):
        return values[production.WRITER_KEY], values[production.HEAD_KEY]

    def read(self, *, deadline=None):
        etag, properties, raw = self.transport.read(deadline=deadline)
        scoped = self.scoped(raw)
        if self.expected is not None:
            require(self.expected == self.fence(scoped),
                    "The Drive writer or watermark changed after acceptance.")
        return etag, properties, scoped

    def claim(self, base, confirmation, previous, *, new):
        super().claim(base, confirmation, previous, new=new)
        self.expected = None
        self.checked_at = self.transport.clock()

    def check(self, *, force=False):
        now = self.transport.clock()
        if not force and (self.pause_reason or now - self.checked_at < OWNERSHIP_POLL_SECONDS
                          or (self.poll_deadline is not None and now >= self.poll_deadline)):
            return None
        try:
            etag, properties, values = self.read(deadline=None if force else self.poll_deadline)
        except DriveWriteError as error:
            if force or error.category not in {"retry_deadline", "transient_backend_failure"}:
                raise
            self.pause_reason = "drive_ownership_read_retry_exhausted"
            return None
        if not self.owner or self.fence(values) != (self.owner, self.head):
            raise PermissionError("This attempt no longer holds the expected DNANet writer and watermark.")
        self.checked_at = self.transport.clock()
        return etag, properties

    def update(self, etag, properties, changes, *, operation):
        before = self.scoped(property_values(properties))
        expected, intended = self.fence(before), self.fence(before | changes)
        scoped_changes = {self.keys[k]: v for k, v in changes.items()}
        for attempt in range(1, self.transport.attempts + 1):
            try:
                return self.transition.update(etag, properties, scoped_changes, operation=operation)
            except DriveWriteError as error:
                if error.category == "rate_limited":
                    delay = self.transport.backoff(attempt, error.retry_after)
                    if delay is None:
                        raise
                elif error.category in {"stale_precondition", "ambiguous_write_outcome", "writer_conflict"}:
                    delay = FENCE_BACKOFF[attempt - 1] if attempt <= len(FENCE_BACKOFF) else None
                else:
                    raise
                if delay is not None:
                    self.transport.wait_retry(delay, operation, error.status)
                etag, properties, raw = self.transport.read(f"{operation}_reconcile")
                current = self.fence(self.scoped(raw))
                if current == intended:
                    # A claim can only adopt its own unique attempt ID after a write was attempted.
                    return etag
                if current != expected:
                    raise PermissionError(f"Drive {operation} stopped because the writer or watermark changed.") from error
                if delay is None or attempt == self.transport.attempts:
                    raise

class PreservingArchive(production.ArchiveGenerations):
    def rotate(self, retained):
        pass  # All generations are retained, so rotation performs no Drive mutation.


class PrecisionCheckpoints(production.ProductionCheckpoints):
    def __init__(self, local, branch, reader, identity, writer, settings, execution):
        self.reader = reader
        super().__init__(local, branch / "manual/checkpoints", branch / "epoch_archive",
                         identity, settings.get("log", emit), writer, settings, settings["gpu"], execution)
        self.backend = PreservingArchive(self.backend.directory, self.backend.archive, writer)
        self.active_runtime = settings["runtime"]

    def load(self, reference, path=None):
        if path is None and reference in (self.reader.source, self.reader.refs["best.pt"]):
            return self.reader.load(reference)
        return super().load(reference, path)

    def validate(self, state, reference):
        super().validate(state, reference)
        require(state["scaler"] == {}, "A reduced-precision scale was carried into the unscaled lineage.")

    def archive_receipt(self, reference, epoch):
        if reference == self.reader.refs["best.pt"]:
            require(epoch == 1, "Inherited E1 reference differs.")
            return
        return super().archive_receipt(reference, epoch)

    def open(self, *, new, verify_state=None):
        require(not new, "This is an exact-state continuation.")
        self.writer.check(force=True)
        directory = self.backend.directory
        owner_path = directory / "full_run.json"

        bootstrap = not any(directory.glob("commit-*.json"))
        if not bootstrap:
            recovered = manual.MountedCheckpoints.open(self, new=False)
            self.verify_head()
        else:
            require(self.writer.head is None, "A production watermark exists without its mounted journal.")
            self.backend.archive.mkdir(exist_ok=True)
            self.source, self.sequence = self.reader.source, self.reader.source["sequence"]
            self.refs = {name: self.reader.refs[name] for name in ("best.pt", "last.pt", "latest_step.pt")}
            recovered = self.reader.load(self.source)
        require(self.source == self.settings["head"], "The accepted checkpoint changed before restoration.")
        self.migration = self.settings.get("migration")
        if verify_state:
            verify_state(recovered | {"scaler": {}} if self.source["id"] == G18 else recovered)
        if bootstrap:
            self.owner = {"uuid": self.reader.owner["uuid"], "identity": self.identity,
                          "identity_sha256": self.identity_digest}
            if not directory.exists():
                self.backend.initialize()
            else:
                require((directory / "objects").is_dir(), "Bootstrap objects directory is missing.")
            if owner_path.exists():
                require(manual.read_record(owner_path) == self.owner, "Interrupted bootstrap owner differs.")
            else:
                manual.publish_record(owner_path, self.owner)
            self.save(recovered | {"scaler": {}})
        else:
            for ref in {item["id"]: item for row in self.read_records() for item in row["refs"].values()
                        if item["role"] == "epoch" and item["sequence"] <= self.source["sequence"]}.values():
                if ref == self.reader.refs["best.pt"]:
                    continue
                try:
                    archived = manual.read_record(self.backend.archive / f"{ref['id']}.json")
                    payload = self.backend.archive / f"{ref['id']}.pt"
                    if archived["checkpoint"] == ref and training.manifest_digest(payload) == ref["sha256"]:
                        continue
                    raise ValueError("Archived epoch differs.")
                except FileNotFoundError:
                    epoch_state = recovered if ref == self.source else self.load(ref)
                    self.archive_receipt(ref, epoch_state["completed_epoch"])
        return recovered

    def save(self, state, *, improved=False):
        state = state | {"dnanet_train_precision": self.settings["precision"]}
        return super().save(state, improved=improved)


def make_run(saved, device, kernels, model_name, data, settings, store, output, *, log=emit, pause=None):
    config = settings["identity"]["config"]
    require(protocol.fingerprint(config["architecture"]) == protocol.fingerprint(kernels["MODEL_CONFIG"]),
            "The checkpoint model configuration differs from the frozen DNANet architecture.")
    training.seed_randomness(config["seed"], cuda=device.type == "cuda")
    model = kernels[model_name](**config["architecture"]).to(device)
    require(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
            == protocol.POLICY["models"]["dnanet"]["parameters"], "The frozen parameter count differs.")
    # Initialization is provenance for this resume. The verified snapshot restores every tensor and RNG stream.
    log("initialization_provenance", historical_sha256=saved["identity"]["initial_model_sha256"],
        fresh_runtime_sha256=training.initial_model_digest(model))
    optimizer, scheduler, scaler = kernels["create_optimizer"](model, config, device_type=device.type)
    require(not scaler.is_enabled() and scaler.state_dict() == {}, "The retired FP16 GradScaler must stay disabled.")
    configure_precision(kernels, settings["precision"])
    return full.FullRun(model, optimizer, scheduler, scaler, device, config, kernels, data, store, output, log,
                        interval=settings["interval"], pause_request=pause)


def state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and actual.dtype == expected.dtype and torch.equal(
            actual.detach().cpu(), expected.detach().cpu())
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(state_equal(actual[key], value)
                                                        for key, value in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(state_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def restore_exact(run, state):
    run.restore(state)
    for name, actual in (("model", run.model.state_dict()), ("optimizer", run.optimizer.state_dict()),
                         ("scheduler", run.scheduler.state_dict()), ("scaler", run.scaler.state_dict()),
                         ("rng", training.rng_state(cuda=run.device.type == "cuda"))):
        require(state_equal(actual, state[name]), f"{name} differs after checkpoint restoration.")
    require(state_equal(run.state, {key: state[key] for key in run.state})
            and run.learning_rates() == state["learning_rates"], "Cursor, plan, LR or history differs after restore.")


def validate_replay(branch, scratch, reader, saved, settings, environment, *, head_state, known_hashes, deadline):
    info, device, kernels, model_name, sample_name, roles, _ = environment
    cuda = device.type == "cuda"
    # Use mounted Drive for measured commits and corrupt only disposable evidence.
    (branch / "manual").mkdir()
    output = scratch / "disposable-output"
    output.mkdir()

    class ValidationWriter:
        head = None

        def check(self, *, force=False):
            pass

        def checkpoint(self, ref, owner):
            self.head = f"{ref['sequence']}:{ref['id']}:{owner}"

    def check_time():
        require(time.monotonic() < deadline, "Acceptance reached the user-entered session limit.")

    panel = validation_panel(roles["full_epoch_selection"])
    data = make_data(roles, kernels, sample_name, saved, panel=panel, known_hashes=known_hashes)
    commits = []

    def log(event, **fields):
        if event == "checkpoint_verified":
            commits.append(fields["total_s"])
        emit(event, **fields)

    store = PrecisionCheckpoints(output, branch, reader, settings["identity"], ValidationWriter(),
                                 settings | {"head": reader.source, "log": log}, {})
    run = make_run(saved, device, kernels, model_name, data, settings | {"interval": 86400}, store, output)
    if head_state["generation"] != G18:
        restore_exact(run, head_state)
        verify_tensors(head_state["model"], head_state["optimizer"])
    store.open(new=False, verify_state=lambda state: restore_exact(run, state))
    seed_ref = store.source
    seed = store.load(seed_ref)
    require(seed["parent"]["id"] == G18 and seed["cursor"]["samples"] == FIRST
            and seed["sequence"] == 19 and seed["optimizer_attempts"] == ATTEMPTS and seed["scaler"] == {},
            "Disposable G19 did not preserve the exact transition state.")
    native_terms = kernels["segmentation_training_terms"]
    after_window = run.after_window
    frames = 0
    last_frame = {}
    last_batch = None
    fusion = {}
    train_shapes = {}
    replay_deadline = deadline
    for name, module in (("conv1", run.model.fusion[0].conv1), ("bn1", run.model.fusion[0].bn1),
                         ("fusion", run.model.fusion[0])):
        def seen(_, args, activations, name=name):
            fusion[name] = (activations.dtype, torch.isfinite(activations.detach()).all())
        module.register_forward_hook(seen)

    def measured_terms(model, batch, device, amp, pin_memory, *, pos_weight):
        nonlocal frames, last_frame, last_batch
        check_time()
        last_frame = {"sample": FIRST + frames + 1, "image_id": batch["metadata"][0]["image_id"]}
        last_batch = batch
        fusion.clear()
        outputs, losses = native_terms(model, batch, device, amp, pin_memory, pos_weight=pos_weight)
        expected_dtype = torch.bfloat16 if settings["precision"] == "bf16" else torch.float32
        require(len(outputs) == 4 and all(out.dtype == expected_dtype for out in outputs)
                and all(loss.dtype == torch.float32 for loss in losses.values())
                and fusion.keys() == {"conv1", "bn1", "fusion"} and fusion["conv1"][0] == expected_dtype,
                f"Precision or head contract differs at {last_frame}.")
        finite = [flag for _, flag in fusion.values()] + [
            torch.isfinite(t.detach()).all() for t in (*outputs, *losses.values())]
        if not torch.stack(finite).all().item():
            bad = [name for name, (_, flag) in fusion.items() if not flag.item()]
            heads = [name for name, out in zip(("aux1", "aux2", "aux3", "fused"), outputs)
                     if not torch.isfinite(out.detach()).all().item()]
            terms = [name for name, loss in losses.items() if not torch.isfinite(loss.detach()).all().item()]
            raise FloatingPointError(f"Nonfinite replay at {last_frame}. Fusion: {bad}, heads: {heads}, losses: {terms}.")
        height, width = batch["metadata"][0]["original_shape"]
        shape = train_shapes.setdefault(f"{width}x{height}", {"frames": 0, "max_forward_allocated_bytes": 0})
        shape["frames"] += 1
        if cuda:
            shape["max_forward_allocated_bytes"] = max(shape["max_forward_allocated_bytes"],
                                                        torch.cuda.memory_allocated(device))
        frames += 1
        return outputs, losses

    def checked_window(window, **values):
        nonlocal replay_deadline
        require(values["updated"] is True, f"Unscaled gradient or update failed near {last_frame}.")
        after_window(window, **values)
        try:
            verify_tensors(run.model.state_dict(), run.optimizer.state_dict())
        except RuntimeError as error:
            raise FloatingPointError(f"{error} Last frame: {last_frame}.") from error
        if frames == 16:
            elapsed = time.monotonic() - started
            replay_deadline = min(deadline, started + max(180, 4 * elapsed * (LAST - FIRST) / frames))
            emit("adaptive_replay_timeout", warmup_frames=frames, warmup_s=elapsed,
                 replay_limit_s=replay_deadline - started)
        require(time.monotonic() < replay_deadline, "The bounded replay exceeded its measured time allowance.")

    kernels["segmentation_training_terms"] = measured_terms
    run.after_window = checked_window
    run.phase_start_samples = FIRST
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    emit("precision_replay_start", precision=settings["precision"], from_cursor=FIRST, to_cursor=LAST,
         inherited_overflows=OVERFLOWS, scaler="disabled")
    try:
        kernels["train_epoch"](run.model, islice(run.loader(optimize=True), LAST - FIRST), run.optimizer,
                               run.scaler, device, run.config, full=run)
    except FloatingPointError:
        emit("precision_replay_nonfinite", precision=settings["precision"], **last_frame)
        raise
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    peak_allocated, peak_reserved = ((torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
                                    if cuda else (0, 0))
    updates = (LAST - FIRST) // 4
    require(frames == LAST - FIRST and run.cursor["samples"] == LAST
            and run.state["global_optimizer_step"] == STEP + updates
            and run.state["optimizer_attempts"] == ATTEMPTS + updates and run.state["overflow_total"] == OVERFLOWS,
            "Replay did not complete every bounded window with an optimizer update.")
    require(set(train_shapes) == {f"{width}x{height}" for width, height in SHAPES},
            "The replay did not exercise all three native Train resolutions.")
    require(state_equal(run.state["history"], saved["history"]) and state_equal(run.state["plan"], saved["plan"]),
            "Replay changed the committed history or permutation.")
    run.save()
    end_ref = store.source
    end = store.load(end_ref)
    restore_exact(run, end)
    verify_tensors(end["model"], end["optimizer"])
    require(end["parent"]["id"] == seed_ref["id"] and end["cursor"]["samples"] == LAST
            and end["scaler"] == {} and all(int(s["step"]) == STEP + updates for s in end["optimizer"]["state"].values()),
            "Replay checkpoint failed cursor, optimizer or scaler read-back.")
    run.model.eval()
    with torch.inference_mode():
        heads, losses = native_terms(run.model, last_batch, device, run.config["validation_amp"],
                                    run.config["pin_memory"], pos_weight=run.config["pos_weight"])
    require(len(heads) == 4 and all(t.dtype == torch.float32 and torch.isfinite(t).all().item()
                                    for t in (*heads, *losses.values())),
            "The FP32 evaluation path failed on a cached Train frame.")
    check_time()
    # Model the journal behavior after an interrupted write into the latest payload.
    with store.backend.payload(end_ref).open("r+b") as payload:
        payload.truncate(end_ref["bytes"] - 1)
    store.settings = store.settings | {"head": seed_ref}
    store.open(new=False, verify_state=lambda state: restore_exact(run, state))
    require(store.source == seed_ref, "Corruption did not recover the preceding committed boundary.")
    restore_exact(run, end)

    # Time the unmodified 25-threshold path on the frozen Epoch Selection panel.
    kernels["segmentation_training_terms"] = native_terms
    counts = Counter((int(row["image_width"]), int(row["image_height"])) for row in roles["full_epoch_selection"])
    validation = {}
    run.validation_progress = lambda *_: check_time()
    for (width, height), indices in panel.items():
        batches = (kernels["collate_segmentation"]([data["val_sample"](index, False)]) for index in indices)
        losses, _, profile = kernels["validate_epoch"](run.model, batches, device, run.config, full=run)
        require(all(math.isfinite(value) for value in losses.values()), "Nonfinite FP32 Epoch Selection loss.")
        require(profile["val_images"] == len(indices), "Incomplete Validation benchmark panel.")
        validation[f"{width}x{height}"] = profile | {"population": counts[width, height]}
    weighted_validation_seconds = sum(row["population"] / row["val_images_per_second"] for row in validation.values())
    validation_fps = len(roles["full_epoch_selection"]) / weighted_validation_seconds
    return {"first": FIRST, "last": LAST, "updates": updates, "final_step": STEP + updates,
            "final_attempts": ATTEMPTS + updates, "historical_overflows": OVERFLOWS, "new_overflows": 0,
            "scaler": "disabled", "checkpoint_roundtrip": True, "checkpoint_rollback": True, "finite_fp32_state": True,
            "train_dtype": settings["precision"], "loss_dtype": "fp32", "validation_dtype": "fp32",
            "fp32_evaluation_check": True, "device": device.type,
            "elapsed_s": elapsed, "train_fps": frames / elapsed, "validation_fps": validation_fps,
            "train_shapes": train_shapes, "validation_shapes": validation, "checkpoint_seconds": commits,
            "peak_allocated_bytes": max(peak_allocated, *(row["val_peak_allocated_bytes"] for row in validation.values())),
            "peak_reserved_bytes": max(peak_reserved, *(row["val_peak_reserved_bytes"] for row in validation.values())),
            "total_vram_bytes": info["total_vram_bytes"], "checkpoint_bytes": end_ref["bytes"],
            "gpu": info["gpu"]}


def branch_state(root, scratch, http, reader, saved, fixed, settings, *, deadline=None):
    family = root / "recovery_branches" / RUN
    _, _, properties = production.DriveWriter(http, production.NOTEBOOK_IDS["dnanet"],
                                               deadline=deadline, **DRIVE_RETRIES).read()
    observed = []
    for mode in ("bf16", "fp32"):
        candidate = family / branch_name(mode)
        keys = BranchWriter(http, fixed, mode).keys.values()
        if candidate.exists() or any(properties.get(key) for key in keys):
            observed.append(mode)
    require(len(observed) <= 1, "Two production branch lineages exist. Reconcile the authoritative head.")
    initial = observed[0] if observed else settings["precision"]
    branch = family / branch_name(initial)
    writer = BranchWriter(http, fixed, initial)
    values = writer.scoped(properties)
    writer.head = values[production.HEAD_KEY]
    writer_value = values[production.WRITER_KEY]
    if not observed:
        return branch, initial, settings["identity"], reader.source, saved, writer_value, writer.head

    local = scratch / f"head-{uuid4().hex}"
    local.mkdir()
    mounted = branch / "manual/checkpoints"
    owner_path = mounted / "full_run.json"
    initial_lineage = lineage(reader, saved, initial)
    historical = manual.read_record(branch / "lineage.json")
    identity = settings["identity"] | {"dnanet_precision_transition": historical}
    require(historical == (initial_lineage | {"worker_sha256": historical["worker_sha256"]}),
            "Existing branch lineage does not validate against the pinned G18 source.")
    if owner_path.is_file():
        owner = manual.read_record(owner_path)
        require(owner["uuid"] == reader.owner["uuid"] and owner["identity"] == identity
                and owner["identity_sha256"] == protocol.fingerprint(identity), "Recovery journal owner differs.")
    if not any(mounted.glob("commit-*.json")):
        previous = manual.read_record(branch / "manual/last_attempt.json")
        require(writer.head is None and previous["run_id"] == RUN,
                "An interrupted bootstrap lacks consistent G18 lineage.")
        return branch, initial, identity, reader.source, saved, writer_value, writer.head
    store = PrecisionCheckpoints(local, branch, reader, identity, writer, settings, {})
    current = manual.MountedCheckpoints.open(store, new=False)
    store.verify_head()
    require(current["history"][:len(saved["history"])] == saved["history"]
            and store.source["sequence"] > reader.source["sequence"],
            "The resumed branch discarded pre-G18 history or moved before G18.")
    return branch, initial, identity, store.source, current, writer_value, writer.head


def head_summary(branch, ref, state, writer, watermark):
    return {"branch": branch.name, "checkpoint": ref, "completed_epoch": state["completed_epoch"],
            "epoch": state["epoch"], "samples": state["cursor"]["samples"], "phase": state["phase"],
            "writer": writer, "watermark": watermark}


def transition_record(state, ref, settings):
    before = state.get("e01_operational_runtime", state["identity"]["runtime"])
    prior_gpu = state.get("e01_operational_gpu")
    if not prior_gpu:
        (name, capability), = before["cuda_devices"]
        prior_gpu = production.gpu_type(name, capability)
    initial = state["identity"].get("dnanet_precision_transition", {}).get("train_precision")
    prior_precision = state.get("dnanet_train_precision", initial or "selective_fp32")
    fields = sorted(key for key in before.keys() | settings["runtime"].keys()
                    if before.get(key) != settings["runtime"].get(key))
    return {"checkpoint": ref, "from_gpu": prior_gpu, "to_gpu": settings["gpu"],
            "from_precision": prior_precision, "to_precision": settings["precision"],
            "runtime_changes": fields, "source_runtime": before, "target_runtime": settings["runtime"],
            "reproducibility": production.GPU_WARNING}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def continuation_limits(deadline, budget, *, now):
    reserve = budget.buffer
    require(deadline is None or (positive(deadline) and deadline - now > reserve),
            "The confirmed session limit must still cover the measured safe-pause reserve.")
    hard_stop = budget.started + budget.limit
    if deadline is not None:
        hard_stop = min(hard_stop, deadline)
    require(now < hard_stop - reserve, "The attempt has reached its safe-pause reserve.")
    return hard_stop, hard_stop - reserve


def pause_reason(deadline, budget, writer, stop_file, *, now):
    if stop_file.exists():
        return "operator_requested_safe_stop"
    if deadline is not None and now >= deadline - budget.buffer:
        return "session_time_reached_safety_reserve"
    return budget.pause() or writer.pause_reason


def forecast(state, result, cu_rate, *, interval, seed_checkpoint=False):
    train_size, val_size = 27038, 3020
    phase, completed = state["phase"], state["completed_epoch"]
    checkpoint_s = max(result["checkpoint_seconds"])
    output = []
    for target in (5, 8, 12):
        epochs = max(0, target - completed)
        train_images = epochs * train_size
        post_train_commits = epochs
        if epochs and phase != "epoch_complete":
            train_images -= state["cursor"]["samples"]
            post_train_commits -= int(phase == "post_train")
        validation_images = epochs * val_size
        train_s = train_images / result["train_fps"]
        val_s = validation_images / result["validation_fps"]
        commits = math.ceil(train_s / interval) + post_train_commits + epochs + int(bool(epochs and seed_checkpoint))
        seconds = train_s + val_s + commits * checkpoint_s
        cu = seconds * cu_rate / 3600 if positive(cu_rate) else None
        output.append({"target": target, "train_images": train_images, "validation_images": validation_images,
                       "train_s": train_s, "validation_s": val_s, "checkpoint_s": commits * checkpoint_s,
                       "estimated_hours": seconds / 3600, "estimated_cu": cu,
                       "train_images_per_cu": train_images / cu if cu else None,
                       "all_images_per_cu": (train_images + validation_images) / cu if cu else None})
    return output


def accepted_result(result):
    updates = (LAST - FIRST) // 4
    shapes = {f"{width}x{height}" for width, height in SHAPES}
    return (result["first"] == FIRST and result["last"] == LAST and result["updates"] == updates
            and result["final_step"] == STEP + updates and result["final_attempts"] == ATTEMPTS + updates
            and result["historical_overflows"] == OVERFLOWS and result["new_overflows"] == 0
            and result["scaler"] == "disabled" and result["checkpoint_roundtrip"] is True
            and result["checkpoint_rollback"] is True and result["finite_fp32_state"] is True
            and result["fp32_evaluation_check"] is True and result["device"] == "cuda"
            and set(result["train_shapes"]) == set(result["validation_shapes"]) == shapes
            and sum(row["frames"] for row in result["train_shapes"].values()) == LAST - FIRST
            and positive(result["train_fps"]) and positive(result["validation_fps"])
            and len(result["checkpoint_seconds"]) == 2 and all(map(positive, result["checkpoint_seconds"]))
            and 0 < result["peak_allocated_bytes"] <= result["peak_reserved_bytes"] <= result["total_vram_bytes"])


def authorization_token(cap, record):
    return (f"{RUN}:{record['gpu']['profile']}:{record['precision']}:through:{cap}:"
            f"{record['head']['checkpoint']['id']}:{record['id']}")


def receipt_folder(root):
    return root / "recovery_evidence" / RUN / "universal-v1"


def show_forecast(root, state, record, rate):
    result = record["result"]
    interval = protocol.POLICY["checkpoint_interval_seconds"]
    emit("remaining_time_and_cu", gpu=record["gpu"]["profile"], precision=record["precision"],
         cu_per_hour=rate, train_fps=result["train_fps"], validation_fps=result["validation_fps"],
         peak_reserved_bytes=result["peak_reserved_bytes"], checkpoint_seconds=result["checkpoint_seconds"],
         milestones=forecast(state, result, rate, interval=interval, seed_checkpoint=state["generation"] == G18))
    candidates = {}
    for path in receipt_folder(root).glob("*/*.json"):
        try:
            prior = manual.read_record(path)
            if (prior["release"] != record["release"] or prior["g18"] != record["g18"]
                    or not accepted_result(prior["result"])):
                continue
            gpu, precision = prior["gpu"]["profile"], prior["precision"]
            key = gpu, precision
            if key not in candidates or prior["created_at"] > candidates[key]["created_at"]:
                candidates[key] = prior
        except (OSError, ValueError, KeyError, TypeError):
            continue
    candidates[record["gpu"]["profile"], record["precision"]] = record | {"cu_per_hour": rate}
    rows = []
    for (gpu, precision), item in candidates.items():
        bench, observed_rate = item["result"], item["cu_per_hour"]
        projection = forecast(state, bench, observed_rate, interval=interval,
                              seed_checkpoint=state["generation"] == G18)[-1]
        rows.append({"gpu": gpu, "precision": precision, "train_fps": bench["train_fps"],
                     "validation_fps": bench["validation_fps"], "cu_per_hour": observed_rate,
                     "train_images_per_cu": (bench["train_fps"] * 3600 / observed_rate if observed_rate else None),
                     "train_images_per_cu_to_e12_including_overhead": projection["train_images_per_cu"],
                     "all_images_per_cu_to_e12": projection["all_images_per_cu"]})
    emit("measured_gpu_comparison", rows=sorted(rows, key=lambda row: row["train_fps"], reverse=True),
         unmeasured=sorted({"l4", "a100-40gb", "a100-80gb", "g4", "t4"} - {row["gpu"] for row in rows}))


def acceptance(root, settings, fixed, request, info, head):
    identifier = request.get("receipt_id")
    require(production.valid_id(identifier), "Enter the acceptance receipt ID from this Colab runtime.")
    path = receipt_folder(root) / launch.runtime_id() / f"{identifier}.json"
    require(path.is_file(), "Run acceptance on this GPU and VM for the current checkpoint.")
    record = manual.read_record(path)
    result = record["result"]
    key_fields = ("gpu", "profile", "capability", "total_vram_bytes", "torch", "cuda_build", "driver", "cudnn")
    require(record["id"] == identifier and record["source_properties"] == fixed
            and record["runtime_id"] == launch.runtime_id() and record["runtime"] == settings["runtime"]
            and record["release"] == settings["companion_sha256"] and record["g18"]["sha256"] == G18_SHA
            and record["head"] == head and record["precision"] == settings["precision"]
            and record["fp32_approval"] == request.get("fp32_approval")
            and record["fence_verified"] is True
            and all(record["gpu"][name] == info[name] for name in key_fields)
            and result["train_dtype"] == settings["precision"]
            and result["loss_dtype"] == result["validation_dtype"] == "fp32"
            and accepted_result(result),
            "Acceptance receipt does not match this GPU, release, writer or checkpoint.")
    return path, record


def authorize_intermediate_review(branch, state, reference, identity, cap, request):
    review = request.get("intermediate_review")
    if review is None:
        if cap > 5:
            require(state["completed_epoch"] >= 5 and str(request.get("epoch5_review") or "").strip(),
                    "Review the completed E5 or explicitly authorize a continuous E3-to-E12 review schedule.")
        return None
    require(cap == 12 and state["completed_epoch"] >= 3 and isinstance(review, dict)
            and review.get("mode") == "log_and_continue" and review.get("reviewed_epoch") == 3
            and isinstance(review.get("evidence"), str) and review["evidence"].strip()
            and production.valid_id(review.get("checkpoint_id")),
            "The continuous E12 schedule requires an explicit operator review of the archived E3.")
    archive = branch / "epoch_archive"
    checkpoint_id = review["checkpoint_id"]
    archived = manual.read_record(archive / f"{checkpoint_id}.json")
    anchor = archived["checkpoint"]
    require(archived["epoch"] == 3 and archived["identity_sha256"] == protocol.fingerprint(identity)
            and anchor["id"] == checkpoint_id and anchor["sha256"] == review.get("checkpoint_sha256")
            and anchor["sequence"] <= reference["sequence"] and state["history"][2]["epoch"] == 3
            and training.manifest_digest(archive / f"{checkpoint_id}.pt") == anchor["sha256"],
            "The E3 review anchor does not match the verified archive and current lineage.")
    return review


def previous_charge_millicu(branch, previous, reference):
    budget = previous["budget"]
    reserved = budget["attempt_millicu"]
    events = branch / "attempts" / previous["attempt"] / "events.jsonl"
    try:
        last = None
        with events.open(encoding="utf-8") as stream:
            for line in stream:
                last = json.loads(line)
    except (OSError, ValueError):
        return reserved
    if (isinstance(last, dict) and last.get("event") == "mounted_status_verified"
            and last.get("run_id") == RUN and last.get("attempt") == previous["attempt"]
            and last.get("sequence") == reference["sequence"]
            and last.get("cu_rate") == budget["cu_per_hour"] and positive(last.get("estimated_cu"))):
        return math.ceil(last["estimated_cu"] * 1000)
    return reserved


def interrupted_charge_millicu(branch, previous, revision, reference, head, runtime, handoff):
    evidence_ref = revision["interrupted_attempt_evidence"]
    require(isinstance(evidence_ref, dict) and production.valid_id(evidence_ref.get("id"))
            and isinstance(head, dict) and isinstance(handoff, dict), "An interrupted attempt needs recorded handoff evidence.")
    evidence = branch / "manual" / "budget_reconciliations" / f"{evidence_ref['id']}.json"
    record = manual.read_record(evidence)
    attempt = previous["attempt"]
    previous_vm = previous["runtime"]
    writer = head["writer"]
    require(training.manifest_digest(evidence) == evidence_ref.get("sha256")
            and record.get("id") == evidence_ref["id"] and record.get("run_id") == RUN
            and record.get("previous_attempt") == attempt and record.get("previous_runtime") == previous_vm
            and record.get("previous_attempt_sha256") == revision["prior_attempt_sha256"]
            and record.get("current_runtime") == runtime and runtime != previous_vm
            and writer in {f"{attempt}:held", f"{attempt}:released"}
            and record.get("writer") == writer and record.get("watermark") == head["watermark"]
            and record.get("checkpoint") == reference
            and handoff.get("previous_runtime_stopped") is True and handoff.get("previous_attempt") == attempt
            and handoff.get("run_id") == RUN and str(handoff.get("evidence") or "").strip()
            and record.get("termination_evidence") == handoff["evidence"],
            "The interrupted attempt evidence must bind the verified VM handoff, writer and current checkpoint.")
    events = branch / "attempts" / attempt / "events.jsonl"
    require(training.manifest_digest(events) == record.get("events_sha256"),
            "The interrupted attempt log differs from the reconciliation evidence.")
    with events.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    require(rows and all(row.get("run_id") == RUN and row.get("attempt") == attempt
                         and row.get("runtime") == previous_vm for row in rows)
            and all(row.get("event") != "mounted_status_verified" for row in rows)
            and any(row.get("event") == "checkpoint_verified"
                    and all(row.get(key) == value for key, value in reference.items()) for row in rows),
            "The aborted attempt log must verify the current checkpoint and have no terminal status.")
    first, last = rows[0], rows[-1]
    rate = previous["budget"]["cu_per_hour"]
    setup_s, elapsed_s = first.get("elapsed_runtime_s"), last.get("elapsed_s")
    require(first.get("event") == "e01_writer_claimed" and first.get("cu_rate") == rate
            and positive(setup_s) and positive(elapsed_s) and 0 <= first["elapsed_s"] <= elapsed_s,
            "The interrupted attempt log has no usable billing lower bound.")
    elapsed_s += setup_s - first["elapsed_s"]
    meter_minimum = math.ceil(elapsed_s * rate / 3.6)
    before = previous["budget"]["campaign_revision"]["observed_balance_millicu"]
    after, balance = record.get("balance_millicu"), revision.get("observed_balance_millicu")
    observed_at = datetime.fromisoformat(record["observed_at"])
    started_at = datetime.fromisoformat(previous["started_at"])
    require(type(before) is int and type(after) is int and type(balance) is int and 0 < balance <= after < before
            and before - after >= meter_minimum and record.get("baseline_balance_millicu") == before
            and observed_at.tzinfo is not None and started_at.tzinfo is not None
            and (observed_at - started_at).total_seconds() >= last["elapsed_s"]
            and isinstance(record.get("balance_evidence"), str) and record["balance_evidence"].strip(),
            "The observed Colab account debit must cover the interrupted attempt's metered lower bound.")
    return before - balance


def authorize_campaign_budget(branch, plan, historical, previous, pointer, reference, *, required,
                              head=None, runtime=None, handoff=None):
    previous_budget = previous["budget"] if previous is not None else {}
    prior = previous_budget.get("campaign_revision")
    revision = plan.get("campaign_revision")
    require(plan["approved_run_millicu"] == historical["approved_run_millicu"],
            f"The preserved historical ceiling is {historical['approved_run_millicu']} mCU.")
    if revision is None:
        require(not required and prior is None, "Record a reconciled G18 campaign budget revision.")
        return
    require(isinstance(revision, dict) and previous is not None and production.valid_id(previous["attempt"]),
            "A campaign revision requires the preceding signed attempt.")
    cap = prior["limit_millicu"] if prior else previous_budget.get("campaign_limit_millicu")
    prior_spent = prior["spent_millicu"] if prior else 0
    spent, balance = (revision.get(key) for key in ("spent_millicu", "observed_balance_millicu"))
    require(type(cap) is int and 0 < cap <= historical["approved_run_millicu"] and revision.get("limit_millicu") == cap
            and revision.get("g18_sha256") == G18_SHA
            and revision.get("prior_attempt") == previous["attempt"]
            and revision.get("prior_attempt_sha256") == training.manifest_digest(pointer)
            and revision.get("checkpoint") == reference
            and isinstance(revision.get("revision"), str) and revision["revision"].strip()
            and (prior is None or revision["revision"] != prior["revision"])
            and isinstance(revision.get("reconciliation"), str) and revision["reconciliation"].strip(),
            "The budget revision must bind G18, the current head and the previous signed attempt.")
    charge = previous_charge_millicu(branch, previous, reference)
    if "interrupted_attempt_evidence" in revision:
        require(prior is not None, "Interrupted attempt reconciliation requires a previously reconciled campaign.")
        charge = interrupted_charge_millicu(branch, previous, revision, reference, head, runtime, handoff)
    minimum = prior_spent + charge
    require(type(spent) is int and type(balance) is int and minimum <= spent < cap and balance > 0
            and 0 < plan["remaining_run_millicu"] <= min(cap - spent, balance),
            f"Reconcile at least {minimum} mCU already spent and stay within the {cap} mCU campaign and observed balance.")


def execute_continuation(root, work, reader, saved, settings, environment, fixed, observed, inputs, http):
    branch, initial, _, ref, state, writer_value, watermark = observed
    head = head_summary(branch, ref, state, writer_value, watermark)
    info, device, kernels, model_name, sample_name, roles, _ = environment
    evidence, record = acceptance(root, settings, fixed, inputs, info, head)
    request = inputs.get("approval")
    cap = inputs.get("cap")
    require(type(cap) is int and cap in CAPS and isinstance(request, dict)
            and request.get("token") == authorization_token(cap, record)
            and isinstance(request.get("evidence"), str) and request["evidence"].strip(),
            "Continuation requires explicit operator approval for this receipt, GPU, precision, checkpoint and epoch cap.")
    if state["completed_epoch"] >= cap:
        emit("requested_epoch_already_committed", **head)
        return
    control = branch / "manual"
    pointer = control / "last_attempt.json"
    previous = manual.read_record(pointer) if pointer.is_file() else None
    require(previous is not None or not branch.exists(), "Branch has partial state. Reconcile its writer and journal.")
    if (control / "terminal.json").is_file():
        raise PermissionError("The existing experiment has a verified terminal status.")
    previous_root = root / "recovery_branches" / RUN / OLD_BRANCH
    prior_attempt = manual.read_record(previous_root / "manual/last_attempt.json")
    prior = manual.read_record(previous_root / "attempts" / OLD_ATTEMPT / "authorization.json")
    intermediate_review = authorize_intermediate_review(branch, state, ref, settings["identity"], cap, request)
    plan = request["budget"]
    authorize_campaign_budget(branch, plan, prior_attempt["budget"], previous, pointer, ref,
                              required=intermediate_review is not None, head=head, runtime=launch.runtime_id(),
                              handoff=request.get("handoff"))
    require(inputs["cu_per_hour"] == plan["cu_per_hour"] and positive(inputs["cu_per_hour"]),
            "Use the same observed CU/hour in the forecast and the approved attempt.")
    checkpoint_s = max(record["result"]["checkpoint_seconds"])
    require(positive(plan.get("pause_reserve_seconds")), "Enter a positive operator pause reserve.")
    reserve = max(plan["pause_reserve_seconds"], 150 + 3 * checkpoint_s,
                  10 * 4 / record["result"]["train_fps"])
    plan = plan | {"pause_reserve_seconds": reserve}
    budget = launch.ManualBudget(plan, RUN, inputs["started"])
    deadline = inputs["session_deadline"]
    hard_stop, poll_stop = continuation_limits(deadline, budget, now=time.monotonic())
    cfg = settings["identity"]["config"]
    execution = {key: prior[key] for key in ("run_id", "initial_epochs", "initial_reviewed", "no_feasible_reviewed")}
    if "initial_reviewed" in request:
        execution["initial_reviewed"] = request["initial_reviewed"]
    elif "initial_reviewed" in state["reviews"]:
        execution["initial_reviewed"] = [state["reviews"]["initial_reviewed"]["epoch"]]
    require(cap <= cfg["max_epochs"] and (cap <= execution["initial_epochs"]
            or execution["initial_reviewed"] == [execution["initial_epochs"]]),
            "The frozen initial review is required before advancing past its epoch.")
    require(all(epoch <= state["completed_epoch"] for epoch in execution["initial_reviewed"]),
            "The initial review must refer to a completed epoch.")
    execution.update(mode="continue", approval=request["evidence"], pause_after_epoch=cap,
                     validation_amp=False, epoch_authorization=request["token"], precision_receipt=str(evidence),
                     benchmark_review=request["evidence"], precision_review=request["evidence"],
                     epoch5_review=request.get("epoch5_review"), intermediate_review=intermediate_review)
    protocol.authorize({"run_id": RUN, "authorize_training": True, "full_authorization": RUN,
                        "resume": "required", "full_execution": execution})
    require(cfg["validation_amp"] is False and cfg["validation_batch_size"] == cfg["physical_batch_size"] == 1
            and cfg["accumulation_steps"] == 4 and not cfg["amp"], "Frozen E01 numerical or batch policy differs.")
    show_forecast(root, state, record, inputs["cu_per_hour"])
    require(not budget.pause(), "The new attempt has reached its safe-pause reserve.")
    data = make_data(roles, kernels, sample_name, saved, known_hashes=cache.mask_hashes(inputs["project"], roles))
    writer = BranchWriter(http, fixed, initial, deadline=hard_stop, poll_deadline=poll_stop)
    # acceptance() verified the signed disposable fence probe for this exact VM and release.
    writer.capability_verified = record["fence_verified"]
    continuation_limits(deadline, budget, now=time.monotonic())
    writer.expected = writer_value, watermark
    attempt = uuid4().hex
    base = {"run_id": RUN, "architecture": "dnanet", "attempt": attempt, "runtime": launch.runtime_id(),
            "worker": f"pid-{os.getpid()}", "recovery_branch": branch.name}
    writer.claim(base, request.get("handoff"), previous, new=previous is None)
    try:
        transition = settings["identity"]["dnanet_precision_transition"]
        if previous is None:
            branch.mkdir(parents=True, exist_ok=False)
            control.mkdir()
            (branch / "attempts").mkdir()
            manual.publish_record(branch / "lineage.json", transition)
        else:
            require(manual.read_record(branch / "lineage.json") == transition, "Branch lineage changed.")
        local, remote = work / "precision-attempts" / attempt, branch / "attempts" / attempt
        local.mkdir(parents=True)
        remote.mkdir()
        migration = transition_record(state, ref, settings)
        receipt = base | {"started_at": datetime.now(timezone.utc).isoformat(), "approval": request["evidence"],
                          "budget": budget.plan, "session_stop_at_monotonic": deadline, "transition": migration,
                          "validation_receipt": str(evidence), "validation_receipt_sha256": training.manifest_digest(evidence)}
        for path, value in ((remote / "manual_attempt.json", receipt), (pointer, receipt),
                            (remote / "authorization.json", execution), (remote / "runtime.json", record["gpu"])):
            writer.check(force=True)
            manual.publish_record(path, value)
        output = local / "output"
        output.mkdir()
        with launch.AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
            managed = production.ProductionAttempt(remote, log, budget, writer, settings, settings["gpu"])
            managed.emit("e01_writer_claimed", attempt_id=attempt, source=ref, **budget.telemetry())
            managed.emit("dnanet_runtime_transition", **migration)

            stop_file = Path(inputs["stop_file"])

            def pause():
                return (pause_reason(deadline, budget, writer, stop_file, now=time.monotonic())
                        or managed.pause_request())

            store = PrecisionCheckpoints(local, branch, reader, settings["identity"], writer,
                                         settings | {"head": ref, "log": managed.emit, "migration": migration}, execution)
            run = make_run(saved, device, kernels, model_name, data, settings, store, output,
                           log=managed.emit, pause=pause)
            result = run.fit(execution, new=False)
            managed.finish(result, output)
            emit("precision_branch_status", status=result["status"], reason=result["reason"],
                 completed_epoch=result["completed_epoch"], checkpoint=result["checkpoint"], **budget.telemetry())
    finally:
        writer.release()
        emit("precision_branch_writer_released", attempt=attempt, branch=branch.name)


def main():
    root, project, work, scratch, path = map(Path, sys.argv[1:])
    inputs = json.loads(path.read_text(encoding="utf-8"))
    inputs["project"] = project
    mode = inputs["mode"]
    require(mode in {"inspect_gpu", "prepare_cache", "inspect_resume", "validate", "forecast", "continue"},
            "Unknown DNANet mode.")
    if mode == "inspect_gpu":
        inspect_gpu(inputs.get("fp32_approval"), probe=False)
        return
    manual.check_mount(root)
    launch.package_tree(project, json.loads((project / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8")))
    if mode == "prepare_cache":
        roles, _ = cache.frozen_roles(project)
        emit("cache_ready", **cache.prepare_cache(root.parents[1] / cache.ARCHIVE, CACHE, roles,
                                                 cache.mask_hashes(project, roles), emit))
        return
    rate = inputs["cu_per_hour"]
    require(rate is None or positive(rate), "CU/hour must be positive or unspecified.")
    deadline = inputs["session_deadline"]
    require(deadline is None or (positive(deadline) and deadline > time.monotonic()),
            "The confirmed session window has ended.")
    if mode == "validate":
        acceptance_stop = inputs.get("acceptance_deadline")
        if acceptance_stop is not None:
            require(positive(acceptance_stop) and acceptance_stop > time.monotonic(), "Invalid acceptance deadline.")
            deadline = acceptance_stop if deadline is None else min(deadline, acceptance_stop)
        require(deadline is not None, "Provide a bounded deadline for GPU acceptance.")
    info = json.loads(json.dumps(inspect_gpu(inputs.get("fp32_approval"))))
    scope = "drive" if mode in {"validate", "continue"} else "drive.metadata.readonly"
    credentials, _ = google.auth.default(scopes=[f"https://www.googleapis.com/auth/{scope}"])
    with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
        with training.run_lock(Path("/content/irstd-e01-writer-locks") / RUN):
            reader, saved, fixed = inspect_source(root, scratch, http, deadline=deadline)
            environment = validate_environment(project, saved, info)
            *_, roles, runtime = environment
            precision = info["precision"]
            baseline = reader.identity | {"config": reader.identity["config"] | {"amp": False},
                                         "dnanet_precision_transition": lineage(reader, saved, precision)}
            settings = {"run_id": RUN, "precision": precision, "identity": baseline, "gpu": info["profile"],
                        "runtime": runtime, "interval": protocol.POLICY["checkpoint_interval_seconds"],
                        "companion_sha256": inputs["companion_sha256"]}
            observed = branch_state(root, scratch, http, reader, saved, fixed, settings, deadline=deadline)
            branch, initial, identity, ref, state, writer_value, watermark = observed
            head = head_summary(branch, ref, state, writer_value, watermark)
            emit("continuation_head", **head, transition=transition_record(state, ref, settings))
            if mode == "inspect_resume":
                return
            if mode == "forecast":
                _, record = acceptance(root, settings, fixed, inputs, info, head)
                show_forecast(root, state, record, rate)
                return
            if mode == "continue":
                execute_continuation(root, work, reader, saved, settings | {"identity": identity},
                                     environment, fixed, observed, inputs, http)
                return

            BranchWriter(http, fixed, initial, deadline=deadline).probe()
            folder = receipt_folder(root)
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="disposable-mount-", dir=folder) as temporary:
                result = validate_replay(Path(temporary), scratch, reader, saved, settings, environment,
                                         head_state=state, known_hashes=cache.mask_hashes(project, roles), deadline=deadline)
            refreshed = branch_state(root, scratch, http, reader, saved, fixed, settings, deadline=deadline)
            require(head == head_summary(refreshed[0], refreshed[3], refreshed[4], refreshed[5], refreshed[6])
                    and accepted_result(result), "The source advanced or acceptance evidence is incomplete.")
            identifier = uuid4().hex
            record = {"id": identifier, "created_at": datetime.now(timezone.utc).isoformat(),
                      "release": settings["companion_sha256"], "g18": reader.source,
                      "head": head, "source_properties": fixed, "runtime_id": launch.runtime_id(),
                      "runtime": runtime, "gpu": info, "precision": precision, "cu_per_hour": rate,
                      "fp32_approval": inputs.get("fp32_approval"), "fence_verified": True, "result": result}
            target = folder / launch.runtime_id() / f"{identifier}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            manual.publish_record(target, record)
            emit("precision_validation_pass", precision=precision, receipt_id=identifier, receipt=target, result=result,
                 authorization_tokens={cap: authorization_token(cap, record) for cap in CAPS if cap > state["completed_epoch"]})
            show_forecast(root, state, record, rate)


if __name__ == "__main__":
    main()
