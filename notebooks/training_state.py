"""Shared run configuration, reproducibility, checkpoint, and profiling utilities."""

import hashlib
import ctypes
import json
import math
import os
import pickle
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

try:
    import torch
except (ImportError, OSError):
    torch = None


STAGES = {
    "Implementation": (None, None, 0),
    "Smoke": (4, 4, 1),
    "Overfit": (12, 12, 50),
    "Pilot": (512, 128, 4),
    "Full": (None, None, 50),
}
MONITOR = "val_object_f1"
SCHEMA = 1
SEGMENTATION_MODELS = {"unet", "dnanet", "segformer"}
DNANET_EXTENSION_EPOCHS = 8
DNANET_EXTENSION_IDS = {weight: f"pilot-dnanet-pw{weight}-s2026-e08" for weight in (1, 1000)}
DNANET_EXTENSION_THRESHOLDS = (0.96, 0.97, 0.98, 0.99, 0.995, 0.999)
OVERFIT_MILESTONES = (0, 9, 33, 75, 150, 225, 300)
OVERFIT_PHASE_START = {75: 0, 150: 75, 300: 150}
OVERFIT_MANIFEST_SHA256 = "39dcc1921e73db383876a579cafbda2656350f01a00a39229a4d29a403bcdcbc"
OVERFIT_SUBSET_SHA256 = "b3fbfbd0718195d353c515adc592eacf25fb78574e90f9b6ca5213978257ad8d"
OVERFIT_SUBSET = Path(
    "outputs/training_diagnostics/dnanet/overfit/E01/weighted-bce-extended-s2026/verified_subset.csv"
)


def asset_path(value, asset_root, dataset_root):
    path = PurePosixPath(str(value).replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in str(path):
        raise ValueError(f"Expected a project-relative manifest path: {value!r}")
    prefix = PurePosixPath("data/raw/IRDST/IRDST_real")
    if path.is_relative_to(prefix):
        return dataset_root.joinpath(*path.relative_to(prefix).parts)
    return asset_root.joinpath(*path.parts)


def resolve_config(settings, *, output_root, checkpoint_root, drive_mount, extension_preflight=False):
    config = dict(settings)
    stage = config["stage"]
    if stage not in STAGES or config["runtime"] not in {"local", "colab"}:
        raise ValueError("Select a declared execution stage and runtime.")
    for key in ("amp", "pin_memory", "largest_frames"):
        if type(config[key]) is not bool:
            raise ValueError(f"Set {key} explicitly to True or False.")
    if not math.isfinite(config["amp_initial_scale"]) or config["amp_initial_scale"] <= 0:
        raise ValueError("Use a positive finite initial AMP scale.")
    for key in ("seed", "workers", "physical_batch_size", "accumulation_steps"):
        minimum = int(key not in {"seed", "workers"})
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}.")
    if config["seed"] >= 2**32 - 1024:
        raise ValueError("Pick a seed below 2**32 - 1024.")
    lr, decay = (config[key] for key in ("learning_rate", "weight_decay"))
    if not (math.isfinite(lr) and lr > 0 and math.isfinite(decay) and decay >= 0):
        raise ValueError("AdamW needs a positive learning rate and nonnegative weight decay.")
    schedule = config["scheduler"]
    if (not 0 < schedule["factor"] < 1 or type(schedule["patience"]) is not int or schedule["patience"] < 0
            or not 0 <= schedule["min_lr"] <= lr):
        raise ValueError("Invalid ReduceLROnPlateau settings.")
    config["optimizer"] = {"name": "AdamW", "betas": (0.9, 0.999), "eps": 1e-8}
    config["scheduler"] = {"mode": "max", "threshold": 0, "threshold_mode": "abs", "cooldown": 0,
                           **{key: schedule[key] for key in ("factor", "patience", "min_lr")}}
    config["monitor"] = MONITOR
    cu_rate = config["colab_cu_per_hour"]
    if cu_rate is not None and (config["runtime"] != "colab" or not math.isfinite(cu_rate) or cu_rate <= 0):
        raise ValueError("Set CU/hour to a positive measured rate for Colab only.")
    train_size, validation_size, epochs = STAGES[stage]
    epochs = epochs if config["max_epochs"] is None else config["max_epochs"]
    allowed_epochs = {"Implementation": {0}, "Smoke": {1}, "Overfit": range(1, 51),
                      "Pilot": {3, 4, 5}, "Full": {50}}
    if (stage == "Pilot" and config["model"] == "dnanet" and config["experiment"] == "E01"
            and config["runtime"] == "colab" and config["resume"] == "required" and config["seed"] == 2026
            and (config["physical_batch_size"], config["accumulation_steps"]) == (1, 4)
            and config["amp"] and config["amp_initial_scale"] == 128
            and type(config.get("pos_weight")) in (int, float)
            and config["run_id"] == DNANET_EXTENSION_IDS.get(config.get("pos_weight"))):
        allowed_epochs["Pilot"] = {DNANET_EXTENSION_EPOCHS}
    if type(epochs) is not int or epochs not in allowed_epochs[stage]:
        raise ValueError(f"Invalid epoch limit for {stage}.")
    config.update(train_size=train_size, validation_size=validation_size, max_epochs=epochs,
                  effective_batch_size=config["physical_batch_size"] * config["accumulation_steps"],
                  early_stopping_patience=10, checkpoint_threshold=0.5, tolerance_px=3,
                  augmentation=stage != "Overfit" and not config["largest_frames"],
                  train_shuffle=not config["largest_frames"], sampling_version=1,
                  evaluation_split="Train" if stage == "Overfit" else "Validation",
                  resume=config["resume"].lower())
    if config["resume"] not in {"new", "auto", "required"}:
        raise ValueError("Resume must be 'new', 'auto', or 'required'.")
    weight = config.get("pos_weight", 1.0)
    if config["model"] in SEGMENTATION_MODELS:
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("pos_weight must be a finite positive number.")
        config["pos_weight"] = float(weight)
    elif "pos_weight" in config:
        raise ValueError("pos_weight is available only for segmentation.")
    limit = config.get("optimizer_update_limit")
    if limit is not None:
        expected_lr = 0.0003 if config["model"] == "segformer" else 0.001
        if (type(limit) is not int or limit not in OVERFIT_PHASE_START or stage != "Overfit"
                or config["runtime"] != "local" or epochs != 50 or config["seed"] != 2026
                or config["physical_batch_size"] != 1 or config["accumulation_steps"] != 4
                or not config["amp"] or config["amp_initial_scale"] != 128 or lr != expected_lr
                or config["largest_frames"] or (limit > 75 and config["resume"] != "required")
                or (limit == 300 and config["model"] not in {"unet", "segformer"})):
            raise ValueError("Use fixed controlled Overfit settings and resume='required' for continuation.")
        config["diagnostic_subset_sha256"] = OVERFIT_SUBSET_SHA256
    if config["largest_frames"] and stage != "Smoke":
        raise ValueError("Largest-frame sampling is available in Smoke only.")
    if stage == "Implementation":
        return config, None, None
    if extension_preflight and not (stage == "Pilot" and config["model"] == "dnanet"
                                    and config["run_id"] in DNANET_EXTENSION_IDS.values()
                                    and config["runtime"] == "colab" and config["resume"] == "required"
                                    and epochs == DNANET_EXTENSION_EPOCHS and not config["authorize_training"]):
        raise ValueError("Preflight is only available for the unauthorized DNANet extension queue.")
    if config["authorize_training"] is not True and not extension_preflight:
        raise PermissionError(f"{stage} requires authorize_training=True.")
    if (os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_GPU")) and config["runtime"] != "colab":
        raise ValueError("Select the Colab runtime so checkpoint and output persistence is checked.")
    for key in ("model", "experiment", "run_id"):
        if not isinstance(config[key], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config[key]):
            raise ValueError(f"Set {key} using letters, digits, hyphens, or underscores.")
    if stage == "Full":
        raise PermissionError("Use the isolated E01 Full path in run_experiments with run-bound approval.")
    if sys.platform != "linux" and config["workers"]:
        raise ValueError("Use workers=0 with notebook-defined datasets on this platform.")
    roots = tuple(Path(root).resolve() for root in (output_root, checkpoint_root))
    if roots[0].is_relative_to(roots[1]) or roots[1].is_relative_to(roots[0]):
        raise ValueError("Use separate output and checkpoint directory trees.")
    if config["runtime"] == "colab" and not extension_preflight:
        mount = Path(drive_mount).resolve()
        if not mount.is_mount() or not (mount / "MyDrive").is_dir():
            raise FileNotFoundError(f"Mount persistent Google Drive at {mount} first.")
        if any(root == mount or not root.is_relative_to(mount) for root in roots):
            raise ValueError("Colab outputs and checkpoints must be below the mounted Drive.")
    scope = [config["model"], *([] if stage == "Full" else [stage.lower()]),
             config["experiment"], config["run_id"]]
    return config, roots[0].joinpath(*scope), roots[1].joinpath(*scope)


def validate_cuda(amp):
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("Training requires a working PyTorch CUDA runtime.")
    if amp and (not callable(getattr(torch, "autocast", None))
                or not callable(getattr(getattr(torch, "amp", None), "GradScaler", None))):
        raise RuntimeError("FP16 requires torch.autocast and torch.amp.GradScaler.")


def manifest_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sample_indices(records, count, seed, *, largest=False, pad_multiple=32):
    if count is None:
        return None
    if len(records) < count:
        raise ValueError(f"Requested {count} samples from {len(records)} eligible images.")
    selected = []
    if largest:
        height = records.image_height.to_numpy(dtype=np.int64)
        width = records.image_width.to_numpy(dtype=np.int64)
        area = ((height + pad_multiple - 1) // pad_multiple) * ((width + pad_multiple - 1) // pad_multiple)
        selected = list(dict.fromkeys(map(int, (area.argmax(), height.argmax(), width.argmax()))))
    candidates = np.setdiff1d(np.arange(len(records)), selected)
    selected.extend(np.random.default_rng(seed).choice(candidates, count - len(selected), replace=False).tolist())
    return sorted(selected)


def verified_overfit_indices(project, manifest, train_records, *, load_frame, asset_root, dataset_root):
    subset = project / OVERFIT_SUBSET
    if (manifest_digest(manifest) != OVERFIT_MANIFEST_SHA256
            or manifest_digest(subset) != OVERFIT_SUBSET_SHA256):
        raise ValueError("The verified DNANet subset or manifest digest differs.")
    rows = pd.read_csv(subset, dtype={"image_id": str})
    indices = rows.manifest_index.tolist()
    if (len(indices) != 12 or indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(train_records)
            or train_records.index[indices].tolist() != rows.image_id.tolist()):
        raise ValueError("Verified DNANet image IDs do not match their Train positions.")
    for record, verified in zip(train_records.iloc[indices].itertuples(index=False), rows.itertuples(index=False)):
        image, mask = load_frame(record)
        digest = hashlib.sha256(json.dumps([image.dtype.str, image.shape]).encode("ascii") + b"\0")
        digest.update(np.ascontiguousarray(image).data)
        mask_path = asset_path(record.mask_path, asset_root, dataset_root)
        if (image.shape != (verified.height, verified.width) or image.shape != mask.shape
                or digest.hexdigest() != verified.image_sha256
                or manifest_digest(mask_path) != verified.mask_file_sha256
                or np.count_nonzero(mask) != verified.foreground_pixels):
            raise ValueError(f"Verified DNANet frame or mask differs for {record.image_id}.")
    return indices


def completion_path(path, config):
    limit = config.get("optimizer_update_limit")
    if limit is not None and path.name == "complete.json":
        return path.with_name(f"complete-{limit:03d}.json")
    return path


def diagnostic_acceptance(points, *, detector, stable):
    passing = [
        point for point in points
        if stable and point["object_f1"] >= 0.90 and point["pd"] >= 0.90 and point["fppi"] <= 0.10
        and ((point["box_recall"] >= 0.75 and (point["ap50"] or 0.0) >= 0.75) if detector
             else point["dice"] >= 0.50)
    ]
    return {
        "diagnostic_target_met": bool(passing), "numerically_stable": stable,
        "passing_thresholds": [point["threshold"] for point in passing], "pilot_authorized": False,
    }


def unweighted_bce_by_class(logits, target, valid):
    valid = valid.to(logits.device).bool()
    target = target.to(logits.device).bool() & valid
    background = valid & ~target
    logits = logits.detach().float().masked_fill(~valid, 0)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    return torch.stack((loss.masked_fill(~target, 0).sum(), loss.masked_fill(~background, 0).sum(),
                        target.sum(), background.sum()))


def summarize_class_bce(totals):
    foreground, background, foreground_count, background_count = totals.tolist()
    return {
        "unweighted_foreground_bce": foreground / foreground_count if foreground_count else None,
        "unweighted_background_bce": background / background_count if background_count else None,
        "foreground_pixels": int(foreground_count), "background_pixels": int(background_count),
    }


def epoch_seed(seed, epoch, stream=0):
    return (seed + 3 * epoch + stream) % 2**32


def initial_model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def seed_randomness(seed, *, cuda):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)


def rng_state(*, cuda):
    algorithm, keys, position, cached, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": (algorithm, keys.tolist(), position, cached, value),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng(state, *, same_cuda, cuda, fallback_seed):
    random.setstate(state["python"])
    algorithm, keys, position, cached, value = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, cached, value))
    torch.set_rng_state(state["torch_cpu"])
    if cuda:
        if same_cuda and len(state["torch_cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
            return "restored"
        torch.cuda.manual_seed_all(fallback_seed)
        return "reseeded"
    return "unavailable"


def runtime_details(environment, device, runtime):
    details = {**environment, "execution_environment": runtime, "system": platform.system(),
               "python_version": platform.python_version(), "torch_version": str(torch.__version__),
               "cudnn_version": torch.backends.cudnn.version(), "cuda_devices": [],
               "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
               "cudnn_deterministic": torch.backends.cudnn.deterministic,
               "cudnn_benchmark": torch.backends.cudnn.benchmark}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        details.update(cuda_device=str(device), free_vram_bytes=free, total_vram_bytes=total,
                       cuda_devices=[(torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
                                     for index in range(torch.cuda.device_count())])
    return json.loads(json.dumps(details))


def cuda_driver_version():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return ", ".join(sorted(set(result.stdout.split()))) or None


def runtime_matches(old, current):
    keys = ("execution_environment", "system", "python_version", "torch_version", "cuda_build",
            "cuda_runtime", "driver", "cudnn_version", "cuda_device", "cuda_devices", "packages", "nvidia_gpus")
    # Driver versions matter, but changing free memory does not define a new runtime.
    def comparable(info, key):
        value = info.get(key)
        if key == "nvidia_gpus" and value is not None:
            return [(item["name"], item["driver"]) for item in value]
        return value
    return all(comparable(old, key) == comparable(current, key) for key in keys)


def verify_extension_runtime(expected, current):
    flags = ("deterministic_algorithms", "cudnn_deterministic", "cudnn_benchmark")
    if not runtime_matches(expected, current) or any(expected[key] != current[key] for key in flags):
        keys = ("execution_environment", "system", "python_version", "torch_version", "cuda_build",
                "cuda_runtime", "driver", "cudnn_version", "cuda_device", "cuda_devices", "packages", *flags)
        differences = {key: {"expected": expected.get(key), "actual": current.get(key)}
                       for key in keys if expected.get(key) != current.get(key)}
        raise ValueError(f"DNANet extension runtime mismatch: {differences or 'NVIDIA device inventory'}")
    # Pilot recorded no Linux CUDA runtime version. Verify the loaded libcudart against the recorded build.
    libraries = {Path(line.split(maxsplit=5)[-1]).resolve() for line in
                 Path("/proc/self/maps").read_text().splitlines() if "/libcudart.so." in line}
    if len(libraries) != 1:
        raise RuntimeError(f"Expected one loaded CUDA runtime library, found {len(libraries)}.")
    version = ctypes.c_int()
    if ctypes.CDLL(str(libraries.pop())).cudaRuntimeGetVersion(ctypes.byref(version)):
        raise RuntimeError("cudaRuntimeGetVersion failed.")
    actual = f"{version.value // 1000}.{version.value % 1000 // 10}"
    if actual != expected["cuda_build"]:
        raise RuntimeError(f"Loaded CUDA runtime {actual} differs from the Pilot CUDA build.")
    return actual


def verify_extension_progress(state):
    epoch = state["completed_epoch"]
    steps = 128 * epoch
    optimizer_states = state["optimizer"]["state"]
    parameters = [key for group in state["optimizer"]["param_groups"] for key in group["params"]]
    if (not 4 <= epoch <= DNANET_EXTENSION_EPOCHS or state["global_optimizer_step"] != steps
            or len(parameters) != len(optimizer_states) or set(parameters) != set(optimizer_states)
            or not parameters or any(item["step"].item() != steps for item in optimizer_states.values())
            or any(row["global_optimizer_step"] != 128 * row["epoch"] or row["amp_overflows"]
                   or row["train_images"] != 512 or row["val_images"] != 128 for row in state["history"])
            or state["progress"]["early_stopped"] or not state["scaler"] or not state["scheduler"]
            or len(state["rng"]["torch_cuda"]) != 1):
        raise ValueError(f"Invalid DNANet continuation state at completed epoch {epoch}.")
    return steps


def portable_config(config):
    local_fields = {"resume", "authorize_training", "full_authorization", "runtime", "workers",
                    "pin_memory", "colab_cu_per_hour", "optimizer_update_limit"}
    portable = {key: value for key, value in config.items() if key not in local_fields}
    if portable.get("model") in SEGMENTATION_MODELS:
        portable.setdefault("pos_weight", 1.0)
    return json.loads(json.dumps(portable))


def initial_progress():
    return {"best_metric": None, "best_epoch": 0, "epochs_without_improvement": 0,
            "zero_f1_epochs": 0, "early_stopped": False}


def record_score(progress, epoch, score, patience):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Checkpoint metric must be finite and between 0 and 1.")
    improved = progress["best_metric"] is None or score > progress["best_metric"]
    if improved:
        progress.update(best_metric=score, best_epoch=epoch, epochs_without_improvement=0)
    else:
        progress["epochs_without_improvement"] += 1
    progress["zero_f1_epochs"] = progress["zero_f1_epochs"] + 1 if score == 0 else 0
    progress["early_stopped"] = patience is not None and progress["epochs_without_improvement"] >= patience
    return improved


def atomic_write(path, write, verify=None):
    path = Path(path)
    with NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        with temporary.open("r+b") as file:
            os.fsync(file.fileno())
        if verify is not None:
            verify(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda temp: temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8"))


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as file:
        if sys.platform == "win32":
            import msvcrt
            file.seek(0)
            lock = lambda mode: msvcrt.locking(file.fileno(), mode, 1)
            acquire, release = msvcrt.LK_NBLCK, msvcrt.LK_UNLCK
        else:
            import fcntl
            lock = lambda mode: fcntl.flock(file, mode)
            acquire, release = fcntl.LOCK_EX | fcntl.LOCK_NB, fcntl.LOCK_UN
        try:
            lock(acquire)
        except OSError as error:
            raise RuntimeError(f"Another process holds the run lock: {directory}") from error
        try:
            yield
        finally:
            file.seek(0)
            lock(release)


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema in {path}.")
    epoch = state["completed_epoch"]
    if (epoch < 1 or state["sampling"]["completed_epoch"] != epoch
            or [row["epoch"] for row in state["history"]] != list(range(1, epoch + 1))
            or not 1 <= state["progress"]["best_epoch"] <= epoch):
        raise ValueError(f"Inconsistent epoch or history in {path}.")
    return state


def validate_checkpoint(state, config, checksum):
    if state["manifest_sha256"] != checksum or portable_config(state["config"]) != portable_config(config):
        raise ValueError("Checkpoint configuration or manifest differs from the requested run.")


def open_run(output, directory, config, checksum):
    owner_path = directory / "run.json"
    output_owner_path = output / "run_owner.json"
    last = directory / "last.pt"
    limit = config.get("optimizer_update_limit")
    phase_start = OVERFIT_PHASE_START.get(limit, 0)
    if phase_start:
        previous_phase = completion_path(directory / "complete.json", {"optimizer_update_limit": phase_start})
        if not previous_phase.is_file() or json.loads(previous_phase.read_text(encoding="utf-8")).get(
            "global_optimizer_step"
        ) != phase_start:
            raise ValueError(f"Continuation requires the completed {phase_start}-update phase.")
    identity = {"config": portable_config(config), "manifest_sha256": checksum}
    if owner_path.exists():
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
        if (owner["manifest_sha256"] != checksum
                or portable_config(owner["config"]) != identity["config"]):
            raise ValueError(f"Run identity, configuration, or manifest differs in {directory}.")
        if config["resume"] == "new" or completion_path(directory / "complete.json", config).exists():
            raise FileExistsError(f"Run already exists or is complete: {directory}")
    else:
        if config["resume"] == "required":
            raise FileNotFoundError(last)
        if (any(path.name != ".writer.lock" for path in directory.iterdir())
                or (output.exists() and any(path.name != ".writer.lock" for path in output.iterdir()))):
            raise FileExistsError(f"Run directories contain artifacts without a matching owner: {directory}, {output}")
        owner = {**identity, "run_uuid": uuid.uuid4().hex}
        write_json(owner_path, owner)
    output.mkdir(parents=True, exist_ok=True)
    if output_owner_path.exists():
        if json.loads(output_owner_path.read_text(encoding="utf-8")) != owner:
            raise FileExistsError(f"The output directory belongs to a different run: {output}")
    elif any(path.name != ".writer.lock" for path in output.iterdir()):
        raise FileExistsError(f"The output directory contains artifacts without a matching owner: {output}")
    else:
        write_json(output_owner_path, owner)
    if not last.exists():
        if config["resume"] == "required" or (directory / "best.pt").exists() or (output / "history.csv").exists():
            raise FileNotFoundError(last)
        return None
    state = load_checkpoint(last)
    validate_checkpoint(state, config, checksum)
    if config["run_id"] in DNANET_EXTENSION_IDS.values():
        lineage = owner.get("lineage", {})
        if (lineage.get("run_id") != config["run_id"] or lineage.get("manifest_sha256") != checksum
                or lineage.get("first_new_epoch") != 5 or lineage.get("initial_optimizer_step") != 512
                or not 4 <= state["completed_epoch"] <= DNANET_EXTENSION_EPOCHS):
            raise ValueError("DNANet continuation needs the verified epoch-4 lineage and a committed state.")
        verify_extension_progress(state)
    if limit is not None:
        step = state["global_optimizer_step"]
        if not (phase_start <= step <= limit and step == 3 * state["completed_epoch"]):
            raise ValueError("Checkpoint lies outside the requested controlled Overfit phase.")
    return state


def save_epoch(directory, state, improved):
    last = directory / "last.pt"
    pending = directory / "best.pending.pt"

    def verify(path):
        verified = load_checkpoint(path)
        if verified["completed_epoch"] != state["completed_epoch"]:
            raise ValueError("Checkpoint round trip returned a different epoch.")
        del verified
        if improved:
            atomic_write(pending, lambda temp: shutil.copyfile(path, temp), load_checkpoint)

    atomic_write(last, lambda path: torch.save(state, path), verify)
    if improved:
        os.replace(pending, directory / "best.pt")


def load_best(directory, last, config, checksum):
    pending_path, best_path = (directory / name for name in ("best.pending.pt", "best.pt"))
    expected = last["progress"]["best_epoch"]
    for path in (best_path, pending_path):
        try:
            candidate = load_checkpoint(path)
            validate_checkpoint(candidate, config, checksum)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
            continue
        if (candidate["completed_epoch"] == expected
                and candidate["progress"]["best_metric"] == last["progress"]["best_metric"]):
            if path == pending_path:
                os.replace(path, best_path)
            return candidate
    if expected == last["completed_epoch"]:
        # An interruption can leave last committed while the best name has yet to appear.
        atomic_write(best_path, lambda path: shutil.copyfile(directory / "last.pt", path), load_checkpoint)
        return last
    raise ValueError(f"Best checkpoint for committed epoch {expected} is missing or unreadable in {directory}.")


def history_files(output, history, contract, progress):
    table = pd.DataFrame(history)
    missing = set(contract["required"]) - set(table)
    if missing or table.epoch.tolist() != list(range(1, len(table) + 1)):
        raise ValueError(f"Invalid epoch history. Missing columns: {sorted(missing)}.")
    atomic_write(output / "history.csv", lambda path: table.to_csv(path, index=False))
    write_json(output / "history_metadata.json",
               {"best_checkpoint_epoch": progress["best_epoch"],
                "early_stopping_epoch": len(table) if progress["early_stopped"] else None,
                "evaluation_label": history[0]["evaluation_label"]})


class EpochProfile:
    def __init__(self, device, image_key):
        self.device = device
        self.image_key = image_key
        self.images = self.load_time = self.metric_time = 0
        self.max_input_height = self.max_input_width = 0
        self.max_original_height = self.max_original_width = 0
        self.sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.started = time.perf_counter()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def batches(self, loader, window_size):
        start = time.perf_counter()
        iterator = iter(loader)
        while window := list(islice(iterator, window_size)):
            self.load_time += time.perf_counter() - start
            for batch in window:
                images = batch[self.image_key]
                self.images += len(images)
                self.max_input_height = max(self.max_input_height, images.shape[-2])
                self.max_input_width = max(self.max_input_width, images.shape[-1])
                for row in batch["metadata"]:
                    height, width = row["original_shape"]
                    self.max_original_height = max(self.max_original_height, height)
                    self.max_original_width = max(self.max_original_width, width)
            yield window
            start = time.perf_counter()

    def result(self, phase):
        self.sync()
        elapsed = time.perf_counter() - self.started
        result = {"images": self.images, "images_per_second": self.images / elapsed,
                  "loader_wait_s": self.load_time, "metric_time_s": self.metric_time,
                  "max_input_height": self.max_input_height, "max_input_width": self.max_input_width,
                  "max_original_height": self.max_original_height, "max_original_width": self.max_original_width}
        if self.device.type == "cuda":
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return {f"{phase}_{key}": value for key, value in result.items()} | {f"{phase}_time_s": elapsed}


def estimate_full(history, train_size, val_size, cu_rate):
    train_rate = sum(row["train_images"] for row in history) / sum(row["training_time_s"] for row in history)
    val_rate = sum(row["val_images"] for row in history) / sum(row["validation_time_s"] for row in history)
    hours = STAGES["Full"][2] * (train_size / train_rate + val_size / val_rate) / 3600
    estimated_cu = hours * cu_rate if cu_rate is not None else None
    return {"estimated_full_hours": hours, "assumed_full_epochs": STAGES["Full"][2],
            "train_images_per_second": train_rate, "validation_images_per_second": val_rate,
            "estimated_cu": estimated_cu, "cu_per_hour": cu_rate,
            "train_and_validation_images_per_cu": (train_size + val_size) * STAGES["Full"][2] / estimated_cu
            if estimated_cu else None}


def write_profile(output, checkpoint_dir, history, config, full_train_size, full_val_size):
    scope = ("execution_environment", "gpu", "torch_version", "cuda_build", "precision",
             "physical_batch_size", "effective_batch_size", "workers", "pin_memory", "driver")
    latest = history[-1]
    rows = [row for row in history if all(row.get(key) == latest.get(key) for key in scope)]
    conditions = {key: latest.get(key) for key in scope}
    write_json(output / "training_profile.json", {
        "conditions": conditions, "stage": config["stage"], "epochs_measured": [row["epoch"] for row in rows],
        "evaluation_label": latest["evaluation_label"],
        "estimate_note": "Excludes checkpoints, final reporting and other unmeasured overhead.",
        **estimate_full(rows, full_train_size, full_val_size, config["colab_cu_per_hour"]),
    })
    label = ", ".join(f"{key}={value}" for key, value in conditions.items())
    epochs = f"{label}, {config['stage']}, {len(rows)} measured epoch(s)"
    metrics = {
        "checkpoint_size_bytes": {"value": (checkpoint_dir / "best.pt").stat().st_size,
                                  "conditions": "best.pt training checkpoint, including optimizer and resume state"},
        "training_time_per_epoch_s": {"value": sum(row["training_time_s"] for row in rows) / len(rows),
                                      "conditions": epochs},
        "training_peak_allocated_mib": {"value": max(row["train_peak_allocated_bytes"] for row in rows) / 2**20,
                                        "conditions": epochs},
        "training_peak_reserved_mib": {"value": max(row["train_peak_reserved_bytes"] for row in rows) / 2**20,
                                       "conditions": epochs},
    }
    write_json(output / "efficiency_measurements.json", metrics)
