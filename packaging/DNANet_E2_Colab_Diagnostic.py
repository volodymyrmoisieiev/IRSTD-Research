# Paste this entire cell into a DNANet Colab runtime with one A100 40 GB GPU.
# "selective_fp32_validate" validates the candidate. "replay" reproduces the original FP16 failure.
# "archive_recovery_point" copies the audited lineage to a new recovery-evidence directory.
DNANET_DIAGNOSTIC_MODE = "selective_fp32_validate"
DNANET_MAX_REPLAY_SECONDS = 720
DNANET_RECOVERY_APPROVAL = None

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from collections import deque
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Timer
import time
from zipfile import ZipFile

from google.colab import auth, drive

E01_ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
E01_WORK = Path("/content/irstd-e01-production-v1.2.0")
DNANET_PANEL = Path("/content/irstd-e01-cache/DNANet_G12_E2_7052_8256")
E01_PACKAGE_SHA = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
E01_COMPANION_SHA = "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb"

DNANET_WORKER = r'''
from collections.abc import Mapping
from itertools import islice
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys
from uuid import uuid4

import google.auth
from google.auth.transport.requests import AuthorizedSession
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import e01_colab_data as cache_code
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_training as full
import e01_full_protocol as protocol
import pilot_data
import training_state as training

ROOT, PROJECT, SCRATCH, CACHE = map(Path, sys.argv[1:5])
MODE = sys.argv[5]
RUN_ID = "full-e01-dnanet-reference-ds-s2026"
ATTEMPT = "105fa84d320c4fcba45a5063cd19e9ae"
GEN = "ceec1eda215744b3ab0dac4bb7e3189a"
SHA = "f9dd39440a26cc7223060f0818c7a6c5fa6b8e25397ef6f0556b6c80ca070427"
E1_GEN = "2b1222b58c2348ffb382721f6887b194"
FIRST_CURSOR, STOP_CURSOR = 7052, 8256
HEADS = ("aux1", "aux2", "aux3", "fused")


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, default=str, allow_nan=False), flush=True)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def tensors(value):
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensors(item)


def stats(tensor):
    value = tensor.detach()
    finite = torch.isfinite(value)
    bad = int((~finite).sum().item())
    if bad:
        value = value[finite]
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "nonfinite": bad,
            "min": float(value.min()) if value.numel() else None,
            "max": float(value.max()) if value.numel() else None}


class FirstNonfinite(TorchDispatchMode):
    def __init__(self, modules):
        self.modules = modules
        self.first = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        uninitialized = func._schema.name.startswith(("aten::empty", "aten::new_empty", "aten::resize_"))
        if self.first is None and not uninitialized:
            for output in tensors(result):
                if not torch.isfinite(output.detach()).all().item():
                    self.first = {"operator": str(func), "module": ".".join(self.modules[-1:]),
                                  "output": stats(output),
                                  "inputs": [stats(t) for t in tensors((args, kwargs))][:8]}
                    break
        return result


def head_report(outputs, terms, batch, device, pos_weight, epsilon):
    report = {}
    valid = batch["valid_mask"].to(device).bool()
    target = batch["target"].to(device)
    for name, head in zip(HEADS, outputs):
        logits = head.detach()[valid]
        values = logits.double()
        expected = target[valid].double()
        entry = {"all_logits": stats(head), "valid_logits": stats(logits),
                 "bce_fp32": stats(terms[f"{name}_bce_loss"]),
                 "dice_fp32": stats(terms[f"{name}_dice_loss"])}
        if torch.isfinite(values).all() and torch.isfinite(expected).all():
            probability = values.sigmoid()
            bce = ((1 - expected) * F.softplus(values) +
                   pos_weight * expected * F.softplus(-values)).mean()
            dice = 1 - (2 * (probability * expected).sum() + epsilon) / (
                probability.sum() + expected.sum() + epsilon)
            entry["reference_fp64"] = {"bce": float(bce), "dice": float(dice)}
        report[name] = entry
    return report


def bad_state(model, optimizer):
    groups = {}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_floating_point():
            groups[f"model.{name}"] = tensor.detach()
    for index, state in enumerate(optimizer.state.values()):
        for key in ("exp_avg", "exp_avg_sq"):
            groups[f"adamw.{index}.{key}"] = state[key].detach()
    compact = torch.cat([tensor.reshape(-1) for tensor in groups.values()])
    if torch.isfinite(compact).all().item():
        return []
    return [name for name, tensor in groups.items() if not torch.isfinite(tensor).all().item()]


def inspect_source(writer):
    run_dir = ROOT / "runs" / RUN_ID
    mounted = run_dir / "manual/checkpoints"
    attempt = manual.read_record(run_dir / "manual/last_attempt.json")
    owner = manual.read_record(mounted / "full_run.json")
    expected_head = f"12:{GEN}:{owner['uuid']}"

    def check_released():
        _, _, properties = writer.read()
        require(attempt["attempt"] == ATTEMPT and properties.get(production.WRITER_KEY) == f"{ATTEMPT}:released"
                and properties.get(production.HEAD_KEY) == expected_head,
                "Canonical writer or watermark changed. Reconcile the current lineage before using this replay.")
        return expected_head

    check_released()
    store = manual.MountedCheckpoints(SCRATCH, mounted, owner["identity"], emit)
    archive = run_dir / "epoch_archive"
    store.backend = production.ArchiveGenerations(mounted, archive, None)
    saved = store.open(new=False)
    require(store.source["id"] == GEN and store.source["sequence"] == 12 and store.source["sha256"] == SHA
            and saved["phase"] == "train" and saved["epoch"] == 2 and saved["completed_epoch"] == 1
            and saved["cursor"]["samples"] == FIRST_CURSOR and saved["global_optimizer_step"] == 8523
            and saved["optimizer_attempts"] == 8523 and saved["overflow_total"] == 0,
            "The verified source or exact cursor differs from the investigated checkpoint.")
    e1 = manual.read_record(archive / f"{E1_GEN}.json")
    require(e1["epoch"] == 1 and e1["identity_sha256"] == owner["identity_sha256"]
            and e1["checkpoint"] == store.refs["best.pt"] == store.refs["last.pt"]
            and (archive / f"{E1_GEN}.pt").stat().st_size == e1["checkpoint"]["bytes"]
            and training.manifest_digest(archive / f"{E1_GEN}.pt") == e1["checkpoint"]["sha256"],
            "E1 archive or receipt verification failed.")
    adam = saved["optimizer"]
    steps = sorted({int(item["step"]) for item in adam["state"].values()})
    require(all(torch.isfinite(tensor).all().item() for tensor in tensors((saved["model"], adam["state"]))),
            "Nonfinite checkpoint model state or optimizer tensors.")
    require(len(adam["param_groups"]) == 1 and len(adam["state"]) == 366 and steps == [8523]
            and saved["learning_rates"] == [0.001] and saved["scaler"]["scale"] == 2048.0,
            "Checkpoint optimizer or scaler differs from the audited state.")
    attempt_dir = run_dir / "attempts" / ATTEMPT
    prior = manual.read_record(attempt_dir / "authorization.json")
    runtime_receipt = manual.read_record(attempt_dir / "runtime.json")
    config = saved["identity"]["config"]
    require(prior["run_id"] == RUN_ID and prior["package_sha256"] == runtime_receipt["package"]
            and runtime_receipt["package"] == sys.argv[6] and runtime_receipt["companion"] == sys.argv[7]
            and all(config[field] == prior[field] for field in ("benchmark_review", "precision_review")),
            "The archived attempt evidence differs from the pinned releases or G12.")
    emit("source_verified", checkpoint=store.source, next_zero_based=FIRST_CURSOR,
         next_one_based=FIRST_CURSOR + 1, completed_epoch=1, optimizer_updates=8523,
         adamw_states=len(adam["state"]), adamw_steps=steps, lr=saved["learning_rates"],
         scaler=saved["scaler"], plan_sha256=saved["plan"]["sha256"], e1=e1["checkpoint"],
         writer=f"{ATTEMPT}:released", head=expected_head,
         source_runtime=attempt["runtime"], current_runtime=launch.runtime_id(),
         archived_evidence={name: prior["readiness"][name] for name in ("benchmark", "precision", "drive",
                                                                      "replacement_vm")})
    return saved, check_released, store


def archive_recovery_point(store, check_released):
    run = ROOT / "runs" / RUN_ID
    mounted = run / "manual/checkpoints"
    attempt = run / "attempts" / ATTEMPT
    archive = run / "epoch_archive"
    records = store.read_records()
    require({row["sequence"] for row in records} == {11, 12}, "Expected both audited journal slots.")
    refs = {ref["id"]: ref for row in records for ref in row["refs"].values()}
    files = {store.backend.payload(ref): ref for ref in refs.values()}
    # Preserve every still-present payload, including an E1 duplicate if the journal keeps it.
    e1 = refs[E1_GEN]
    files[archive / f"{E1_GEN}.pt"] = e1
    for path in (mounted / "full_run.json", mounted / "commit-0.json", mounted / "commit-1.json",
                 run / "manual/last_attempt.json", archive / f"{E1_GEN}.json", archive / "legacy-generations.json",
                 *(attempt / name for name in ("authorization.json", "runtime.json", "manual_attempt.json",
                                               "events.jsonl"))):
        files[path] = None
    check_released()
    destination = ROOT / "recovery_evidence" / RUN_ID / f"generation-12-{uuid4().hex}"
    destination.mkdir(parents=True, exist_ok=False)
    inventory = {}
    for source, ref in files.items():
        relative = source.relative_to(run)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = {"bytes": source.stat().st_size, "sha256": training.manifest_digest(source)}
        if ref:
            require(expected == {key: ref[key] for key in expected}, f"Checkpoint changed: {relative}.")
        with source.open("rb") as reader, target.open("xb") as output:
            shutil.copyfileobj(reader, output, 8 * 1024**2)
        require(target.stat().st_size == expected["bytes"]
                and training.manifest_digest(target) == expected["sha256"], f"Backup read-back failed: {relative}.")
        inventory[str(relative)] = expected
    receipt = {"run_id": RUN_ID, "attempt": ATTEMPT, "head": check_released(), "files": inventory}
    path = destination / "verified.json"
    manual.publish_record(path, receipt)
    emit("recovery_snapshot_verified", path=path, files=len(inventory), checkpoint=store.source)


def replay_inputs(saved):
    config = saved["identity"]["config"]
    require((config["amp"], config["physical_batch_size"], config["accumulation_steps"],
             config["pos_weight"], config["workers"]) == (True, 1, 4, 1000, 0),
            "The frozen training settings differ.")
    info = launch.environment(gpu=True, strict=True)
    require(production.runtime_gpu(info) == "a100-40gb", "Expected the original A100 40 GB.")
    device = torch.device("cuda", 0)
    runtime = saved.get("e01_operational_runtime", saved["identity"]["runtime"])
    torch.set_float32_matmul_precision(runtime["float32_matmul_precision"])
    torch.backends.cudnn.allow_tf32 = runtime["cudnn_allow_tf32"]
    if torch.get_num_threads() != runtime["threads"]:
        torch.set_num_threads(runtime["threads"])
    if torch.get_num_interop_threads() != runtime["interop_threads"]:
        torch.set_num_interop_threads(runtime["interop_threads"])
    notebook = PROJECT / "notebooks" / launch.NOTEBOOKS["dnanet"]
    kernels, model_name, sample_name, code = full.notebook_kernels(notebook, "dnanet")
    for name in ("e01_full_training.py", "e01_full_checkpoints.py", "e01_full_protocol.py",
                 "e01_full_policy.json", "training_state.py", "pilot_data.py"):
        code[name] = training.manifest_digest(notebook.with_name(name))
    require(code == saved["identity"]["code"], "Checkpoint and package kernel fingerprints differ.")
    current = full.runtime_fingerprint({"environment": "Managed"}, device) | {
        "numpy": np.__version__, "opencv": kernels["cv2"].__version__, "pillow": kernels["Image"].__version__,
        "torch_config": torch.__config__.show()}
    production.verify_transition(RUN_ID, runtime, current, "a100-40gb", "a100-40gb", {}, None)

    roles, manifest = cache_code.frozen_roles(PROJECT)
    require(manifest == saved["identity"]["manifest"], "Frozen split fingerprints differ.")
    plan = saved["plan"]
    require(plan == full.epoch_plan(len(roles["full_train"]), config["seed"], 2), "Stored epoch plan differs.")
    panel_roles = {role: [] for role in roles}
    panel_roles["full_train"] = [roles["full_train"][index] for index in plan["indices"][FIRST_CURSOR:STOP_CURSOR]]
    return info, device, kernels, model_name, sample_name, roles, panel_roles


def prepare_replay(saved):
    *_, panel_roles = replay_inputs(saved)
    result = cache_code.prepare_cache(ROOT.parent.parent / cache_code.ARCHIVE, CACHE, panel_roles,
                                      cache_code.mask_hashes(PROJECT, panel_roles), emit)
    emit("train_panel_verified", cache=CACHE, train_frames=len(panel_roles["full_train"]), **result)


def replay_train_data(cache, roles, panel_roles, kernels, sample_name):
    # E01 v1.1.1 implements this adapter inside run_worker. The diagnostic supplies
    # the same native Train sample kernel with a cache limited to the replay panel.
    receipt = json.loads(cache_code.receipt_path(cache).read_text(encoding="utf-8"))
    require(receipt["archive_sha256"] == cache_code.ARCHIVE_SHA256
            and receipt["roles_sha256"] == protocol.fingerprint(panel_roles)
            and set(receipt["mask_sha256"]) == {row["image_id"] for row in panel_roles["full_train"]},
            "Train replay panel receipt differs.")
    cache = protocol.verify_cache(cache, panel_roles)
    train_records = protocol.authorized_records(roles, "full_train")
    mask_hashes = receipt["mask_sha256"]

    def load_allowed(record):
        require(record.image_id in mask_hashes, f"Frame {record.image_id} is outside the verified replay panel.")
        image_path = protocol.cache_path(cache, vars(record), "image_path")
        mask_path = protocol.cache_path(cache, vars(record), "mask_path")
        require(training.manifest_digest(mask_path) == mask_hashes[record.image_id],
                f"Train mask SHA-256 differs for {record.image_id}.")
        image, mask = (kernels["load_grayscale"](path) for path in (image_path, mask_path))
        shape = (int(record.image_height), int(record.image_width))
        require(image.shape == mask.shape == shape and image.dtype == np.uint8
                and pilot_data.pixel_digest(image) == record.pixel_sha256
                and int(np.count_nonzero(mask)) == int(record.mask_foreground_pixels),
                f"Allowlisted cache contents differ for image {record.image_id}.")
        return image, mask

    def checked_sample(index, flip):
        result = kernels[sample_name](SimpleNamespace(**train_records[index]), "Train", augment=True,
                                      rng=SimpleNamespace(random=lambda: 0.0 if flip else 1.0))
        for key in ("image", "target", "valid_mask"):
            result[key] = torch.from_numpy(result[key])
        return result

    kernels["load_final_frame"] = load_allowed
    return {"train_size": len(train_records), "train_ids": [row["image_id"] for row in train_records],
            "train_sample": checked_sample}


def replay(saved, source_store, *, validation=None):
    info, device, kernels, model_name, sample_name, roles, panel_roles = replay_inputs(saved)
    data = replay_train_data(CACHE, roles, panel_roles, kernels, sample_name)
    if validation is not None:
        validation.stress(saved, device, kernels, model_name)
    return replay_train(saved, source_store, device, kernels, model_name, data, gpu=info["gpu"], validation=validation)


def replay_train(saved, source_store, device, kernels, model_name, data, *, gpu, validation=None):
    config = saved["identity"]["config"]
    use_cuda = device.type == "cuda"
    training.seed_randomness(config["seed"], cuda=use_cuda)
    model = kernels[model_name](**config["architecture"]).to(device)
    require(training.initial_model_digest(model) == saved["identity"]["initial_model_sha256"],
            "Frozen scratch initialization fingerprint differs.")
    if validation is not None:
        validation.attach(model)
    optimizer, scheduler, scaler = kernels["create_optimizer"](model, config, device_type=device.type)
    run = full.FullRun(model, optimizer, scheduler, scaler, device, config, kernels, data,
                      SimpleNamespace(check_owner=lambda: None), SCRATCH, emit, interval=86400)
    run.restore(saved)

    def deny_save(**_):
        raise RuntimeError("Diagnostic replay cannot publish a checkpoint.")

    run.save = deny_save
    native_terms = kernels["segmentation_training_terms"]
    native_totals = kernels["update_segmentation_totals"]
    native_after_window = run.after_window
    buffers = dict(model.named_buffers())
    before = {}

    def snapshot():
        return {"buffers": {name: value.clone() for name, value in buffers.items()},
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if use_cuda else None}

    def observe_terms(model, batch, device, amp, pin_memory, *, pos_weight):
        before.clear()
        before.update(batch=batch, position=FIRST_CURSOR + observe_terms.frames)
        if validation is None:
            before.update(snapshot())
        observe_terms.frames += 1
        if validation is not None:
            validation.before_sample(before["position"], batch, run.state["global_optimizer_step"])
        outputs, terms = native_terms(model, batch, device, amp, pin_memory, pos_weight=pos_weight)
        if validation is not None:
            validation.after_sample(outputs, terms, lambda: head_report(
                outputs, terms, batch, device, pos_weight, config["loss"]["dice_epsilon"]))
        before["outputs"], before["terms"] = [out.detach() for out in outputs], {
            key: term.detach() for key, term in terms.items()}
        return outputs, terms

    observe_terms.frames = 0

    def observe_totals(sums, terms, pixels, images):
        try:
            native_totals(sums, terms, pixels, images)
        except FloatingPointError:
            before["loss_abort"] = True
            raise

    def after_window(window, **values):
        native_after_window(window, **values)
        if corrupt := bad_state(model, optimizer):
            emit("first_nonfinite_state_after_window", samples=run.cursor["samples"],
                 optimizer_step=run.state["global_optimizer_step"], tensors=corrupt)
            raise RuntimeError("A completed accumulation window left nonfinite model or AdamW state.")
        if validation is not None:
            validation.after_window(run, values["updated"])

    kernels["segmentation_training_terms"] = observe_terms
    kernels["update_segmentation_totals"] = observe_totals
    run.after_window = after_window
    run.phase_start_samples = FIRST_CURSOR
    window_size = config["physical_batch_size"] * config["accumulation_steps"]
    require((STOP_CURSOR - FIRST_CURSOR) % window_size == 0, "Stop at a complete accumulation window.")
    emit("replay_start", source=GEN, stop_cursor=STOP_CURSOR, max_windows=(STOP_CURSOR - FIRST_CURSOR) // window_size,
         gpu=gpu, runtime_matches=True, amp_scale=scaler.get_scale())

    def restore_pre_forward():
        with torch.no_grad():
            for name, value in before["buffers"].items():
                buffers[name].copy_(value)
        torch.set_rng_state(before["cpu_rng"])
        if use_cuda:
            torch.cuda.set_rng_state(before["cuda_rng"], device)

    def report(outputs, terms, batch):
        return head_report(outputs, terms, batch, device, config["pos_weight"], config["loss"]["dice_epsilon"])

    def probe(batch, amp, label):
        outputs, terms = native_terms(model, batch, device, amp, config["pin_memory"],
                                      pos_weight=config["pos_weight"])
        emit("forward_probe", label=label, amp=amp, frame=batch["metadata"][0]["image_id"],
             heads=report(outputs, terms, batch))

    try:
        loader = islice(run.loader(optimize=True), STOP_CURSOR - FIRST_CURSOR)
        kernels["train_epoch"](model, loader, optimizer, scaler, device, config, full=run)
    except FloatingPointError:
        if validation is not None or not before.get("loss_abort"):
            raise
        batch, position = before["batch"], before["position"]
        emit("first_loss_abort", zero_based=position, one_based=position + 1, metadata=batch["metadata"],
             last_complete_cursor=run.cursor["samples"], optimizer_updates=run.state["global_optimizer_step"],
             optimizer_attempts=run.state["optimizer_attempts"], overflows=run.state["overflow_total"],
             scaler=scaler.state_dict(), input=stats(batch["image"]), target=stats(batch["target"]),
             binary_target=bool(((batch["target"] == 0) | (batch["target"] == 1)).all()),
             valid_pixels=int(batch["valid_mask"].sum()),
             nonfinite_loss_keys=[key for key, value in before["terms"].items() if not torch.isfinite(value).all()],
             heads=report(before["outputs"], before["terms"], batch))
        restore_pre_forward()
        emit("pre_forward_state", corrupt=bad_state(model, optimizer))
        probe(batch, True, "same_pre_forward_state_fp16")
        restore_pre_forward()
        probe(batch, False, "same_pre_forward_state_fp32")

        restore_pre_forward()
        modules, hooks = [], []

        def leave_module(*_):
            modules.pop()

        for name, module in model.named_modules():
            hooks.append(module.register_forward_pre_hook(lambda _, args, name=name: modules.append(name or "DNANet")))
            hooks.append(module.register_forward_hook(leave_module))
        trace = FirstNonfinite(modules)
        try:
            images = batch["image"].to(device, non_blocking=config["pin_memory"])
            with trace, torch.autocast(device.type, dtype=torch.float16):
                traced = model(images)
            emit("operator_trace", first_nonfinite=trace.first,
                 nonfinite_valid_logits=[name for name, output in zip(HEADS, traced)
                                         if not torch.isfinite(output[batch["valid_mask"].to(device).bool()]).all()])
            del traced
        finally:
            for hook in hooks:
                hook.remove()

        restore_pre_forward()
        earlier = position - 1
        if earlier >= FIRST_CURSOR:
            plan = saved["plan"]
            neighbor = data["train_sample"](plan["indices"][earlier], plan["flips"][earlier])
            probe(kernels["collate_segmentation"]([neighbor]), True, "preceding_train_frame_at_failing_state")
        # FullRun retains references to the restored cursor dictionaries. Reload the verified bytes for the control.
        run.restore(source_store.load(source_store.source))
        probe(batch, True, "same_frame_at_durable_source_state")
        emit("diagnostic_complete", outcome="loss_abort_reproduced", zero_based=position)
    else:
        require(run.cursor["samples"] == STOP_CURSOR, "The replay stopped before the planned boundary.")
        if validation is not None:
            return validation.finish(run)
        emit("diagnostic_complete", outcome="loss_abort_not_reproduced_within_bound",
             samples=run.cursor["samples"], optimizer_updates=run.state["global_optimizer_step"],
             overflows=run.state["overflow_total"])


scope = "drive" if MODE == "selective_fp32_continue" else "drive.metadata.readonly"
credentials, _ = google.auth.default(scopes=[f"https://www.googleapis.com/auth/{scope}"])
with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
    writer = production.DriveWriter(http, production.NOTEBOOK_IDS["dnanet"])
    with training.run_lock(Path("/content/irstd-e01-writer-locks") / RUN_ID):
        saved, check_released, source_store = inspect_source(writer)
        if MODE == "replay":
            try:
                replay(saved, source_store)
            finally:
                emit("source_head_unchanged", head=check_released())
        elif MODE == "prepare_replay":
            prepare_replay(saved)
            check_released()
        elif MODE == "archive_recovery_point":
            archive_recovery_point(source_store, check_released)
        elif MODE in {"selective_fp32_validate", "selective_fp32_continue"}:
            import dnanet_g12_fp32 as recovery

            record = recovery.lineage(source_store, training.manifest_digest(__file__))
            if MODE == "selective_fp32_validate":
                try:
                    result = replay(saved, source_store, validation=recovery.Validation(emit))
                    receipt = recovery.record_validation(ROOT, RUN_ID, record, result, check_released)
                    emit("selective_fp32_validation_pass", receipt=receipt, result=result)
                finally:
                    emit("source_head_unchanged", head=check_released())
            else:
                request = json.loads(Path(sys.argv[8]).read_text(encoding="utf-8"))
                info, *_ = replay_inputs(saved)
                result = recovery.continuation(ROOT, PROJECT, SCRATCH.parent, source_store, record,
                                               request["approval"], http=http, info=info,
                                               source_attempt=ATTEMPT, started=request["started"])
                emit("selective_fp32_continuation_status", status=result["status"],
                     completed_epoch=result["completed_epoch"], reason=result["reason"])
'''

def dnanet_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_dnanet_subprocess(stage, command, *, cwd=None, env=None, timeout=None):
    output_tail = deque(maxlen=12)
    expired = Event()
    grouped = os.name == "posix"
    limit = f" ({timeout:g}s limit)" if timeout is not None else ""
    print(f"DNANet {stage} starting{limit}.", flush=True)
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, start_new_session=grouped,
        )
    except OSError as error:
        raise RuntimeError(f"DNANet {stage} could not start: {error}") from None

    def stop_child():
        try:
            if grouped:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass

    def hit_timeout():
        expired.set()
        stop_child()

    with process:
        timer = Timer(timeout, hit_timeout) if timeout is not None else None
        if timer is not None:
            timer.start()
        finished = False
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if detail := line.strip():
                    output_tail.append(detail)
            status = process.wait()
            finished = True
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if not finished:
                stop_child()

    tail = output_tail[-1] if output_tail else ""
    if len(tail) > 400:
        tail = tail[:397] + "..."
    detail = f" Last output: {tail}" if tail else " The subprocess produced no output."
    if expired.is_set():
        raise RuntimeError(f"DNANet {stage} timed out after {timeout:g}s.{detail}") from None
    if status != 0:
        raise RuntimeError(f"DNANet {stage} failed with exit code {status}.{detail}") from None
    return list(output_tail)


if DNANET_DIAGNOSTIC_MODE not in {"verify", "replay", "archive_recovery_point",
                                  "selective_fp32_validate", "selective_fp32_continue"}:
    raise ValueError("Unknown DNANet diagnostic or recovery mode.")
REPLAY_MODE = DNANET_DIAGNOSTIC_MODE in {"replay", "selective_fp32_validate"}
RECOVERY_MODE = DNANET_DIAGNOSTIC_MODE.startswith("selective_fp32_")
if DNANET_DIAGNOSTIC_MODE == "selective_fp32_continue" and not isinstance(DNANET_RECOVERY_APPROVAL, dict):
    raise PermissionError("Set the run-bound recovery approval and CU budget after a passing CUDA replay.")
if REPLAY_MODE or RECOVERY_MODE:
    gpu_output = run_dnanet_subprocess("GPU check", ["nvidia-smi", "-L"], timeout=15)
    devices = [line for line in gpu_output if line.startswith("GPU ")]
    if len(devices) != 1 or "A100" not in devices[0] or "40GB" not in devices[0]:
        raise RuntimeError(f"Select one A100 40 GB runtime. Detected: {devices}")
if not os.path.ismount("/content/drive"):
    drive.mount("/content/drive")
E01_WORK.mkdir(parents=True, exist_ok=True)
package = E01_ROOT / "packages/irstd-e01-full-colab-v1.1.1.zip"
companion = E01_ROOT / "packages/e01-production-v1.2.1.zip"
project = E01_WORK / "packages" / E01_PACKAGE_SHA
if dnanet_sha256(package) != E01_PACKAGE_SHA or dnanet_sha256(companion) != E01_COMPANION_SHA:
    raise RuntimeError("The scientific ZIP or production companion failed SHA-256 verification.")
with ZipFile(package) as bundle:
    manifest = json.loads(bundle.read("PACKAGE_MANIFEST.json"))
    if not project.exists():
        project.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=project.parent) as staging:
            candidate = Path(staging) / "verified"
            bundle.extractall(candidate)
            candidate.rename(project)
    for name, entry in manifest["files"].items():
        installed = project / name
        if installed.stat().st_size != entry["bytes"] or dnanet_sha256(installed) != entry["sha256"]:
            raise RuntimeError(f"Staged package integrity differs for {name}.")
auth.authenticate_user()
imports = {"numpy": "numpy", "pandas": "pandas", "PIL": "pillow", "cv2": "opencv-python-headless",
           "matplotlib": "matplotlib", "tqdm": "tqdm", "IPython": "ipython",
           "google.auth": "google-auth", "requests": "requests"}
versions = {"numpy": "2.4.6", "pandas": "2.2.3", "pillow": "11.3.0", "opencv-python-headless": "5.0.0.93",
            "matplotlib": "3.10.0", "tqdm": "4.67.3", "ipython": "7.34.0",
            "google-auth": "2.49.0", "requests": "2.32.4"}
missing = [f"{name}=={versions[name]}" for module, name in imports.items() if importlib.util.find_spec(module) is None]
if REPLAY_MODE:
    for name in ("numpy", "pillow"):
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        pin = f"{name}=={versions[name]}"
        if installed != versions[name] and pin not in missing:
            missing.append(pin)
if missing:
    run_dnanet_subprocess("dependency install", [sys.executable, "-u", "-m", "pip", "install", "--no-deps", *missing])
if ((REPLAY_MODE and not DNANET_PANEL.is_dir()) or
        (DNANET_DIAGNOSTIC_MODE == "selective_fp32_continue"
         and not Path("/content/irstd-e01-cache/IRDST_real_train_only").is_dir())) and not shutil.which("unrar"):
    run_dnanet_subprocess("package index update", ["apt-get", "-qq", "update"])
    run_dnanet_subprocess("unrar install", ["apt-get", "-qq", "install", "-y", "unrar"])
with TemporaryDirectory(prefix="e2-read-only-", dir=E01_WORK) as scratch:
    worker_path = Path(scratch) / "dnanet_e2_worker.py"
    worker_path.write_text(DNANET_WORKER, encoding="utf-8")
    request_path = Path(scratch) / "recovery_request.json"
    if RECOVERY_MODE:
        if "DNANET_RECOVERY_SOURCE" not in globals():
            raise RuntimeError("Load the published Selective FP32 overlay cell first.")
        compile(DNANET_RECOVERY_SOURCE, "dnanet_g12_fp32.py", "exec")
        (Path(scratch) / "dnanet_g12_fp32.py").write_text(DNANET_RECOVERY_SOURCE, encoding="utf-8")
        request_path.write_text(json.dumps({"approval": DNANET_RECOVERY_APPROVAL, "started": time.monotonic()},
                                          allow_nan=False), encoding="utf-8")
    with ZipFile(companion) as bundle:
        for name in ("e01_colab_production.py", "drive_conditional.py"):
            (Path(scratch) / name).write_bytes(bundle.read(name))
    environment = os.environ | {"PYTHONPATH": os.pathsep.join((scratch, str(project / "notebooks"))),
                                "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-u", str(worker_path), str(E01_ROOT), str(project), scratch, str(DNANET_PANEL)]
    modes = {"verify": (("verify", 120),), "archive_recovery_point": (("archive_recovery_point", 300),),
             "replay": (("prepare_replay", None), ("replay", DNANET_MAX_REPLAY_SECONDS)),
             "selective_fp32_validate": (("prepare_replay", None), ("selective_fp32_validate", DNANET_MAX_REPLAY_SECONDS)),
             "selective_fp32_continue": (("selective_fp32_continue", None),)}
    for mode, timeout in modes[DNANET_DIAGNOSTIC_MODE]:
        run_dnanet_subprocess(mode, [*command, mode, E01_PACKAGE_SHA, E01_COMPANION_SHA, str(request_path)],
                              cwd=scratch, env=environment, timeout=timeout)

