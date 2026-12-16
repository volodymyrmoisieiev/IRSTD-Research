"""Run one prepared model notebook in the current interpreter's child process."""

import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZipFile


MODELS = {
    "U-Net": ("05_UNet.ipynb", "unet", "E01", None),
    "DNANet": ("06_DNANet.ipynb", "dnanet", "E01", None),
    "SegFormer-B0": ("07_SegFormer.ipynb", "segformer", "E01", None),
    "YOLO26n Y01": ("08_YOLO.ipynb", "yolo", "Y01", "Y01"),
    "YOLO26n-P2 Y02": ("08_YOLO.ipynb", "yolo", "Y02", "Y02"),
}
ENVIRONMENTS = ("Local", "Colab")
STAGE_DEFAULT_EPOCHS = {"Implementation": 0, "Smoke": 1, "Overfit": 50, "Pilot": 4, "Full": 50}
STAGES = tuple(STAGE_DEFAULT_EPOCHS)
SETTINGS = ("experiment", "run_id", "stage", "physical_batch_size", "accumulation_steps",
            "max_epochs", "resume", "seed", "authorize_training", "full_authorization")
OPTIONAL_SETTINGS = ("pos_weight", "optimizer_update_limit")
IDENTITY = ("model", "experiment", "run_id", "stage", "preprocessing", "physical_batch_size",
            "accumulation_steps", "max_epochs", "seed")
EXTENSION_LINEAGE = Path("outputs/post_pilot/dnanet_extension_lineage.json")
STAGED_LINEAGE_FIELDS = {"staged_output_dir", "staged_checkpoint_dir", "staged_checkpoint_sha256"}


def current_environment():
    if sys.platform == "linux":
        if os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_GPU"):
            return "Colab"
        if Path("/content").is_dir() and importlib.util.find_spec("google") is not None:
            if importlib.util.find_spec("google.colab") is not None:
                return "Colab"
    return "Local"


def nvidia_query(option, fields):
    result = subprocess.run(["nvidia-smi", f"--query-{option}={fields}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=10)
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def runtime_info():
    info = {"environment": current_environment(), "host": platform.node(), "system": platform.platform(),
            "python": sys.version.split()[0], "interpreter": sys.executable, "gpus": []}
    try:
        for index, gpu, name, memory, driver in nvidia_query("gpu", "index,uuid,name,memory.total,driver_version"):
            info["gpus"].append(dict(index=int(index), uuid=gpu, name=name,
                                     memory_mib=int(memory), driver=driver))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        info["gpu_probe_error"] = str(error)
    return info


def select_gpu(gpus, requested):
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        tokens = [token.strip() for token in visible.split(",")]
        if len(gpus) > 1 and any(token.isdigit() for token in tokens):
            raise ValueError("Use GPU UUIDs in CUDA_VISIBLE_DEVICES on a multi-GPU host.")
        gpus = [gpu for gpu in gpus if str(gpu["index"]) in tokens or
                any(token.startswith("GPU-") and gpu["uuid"].startswith(token) for token in tokens)]
    if requested:
        gpus = [gpu for gpu in gpus if gpu["uuid"] == requested]
        if len(gpus) != 1:
            raise ValueError(f"GPU {requested} is unavailable or outside CUDA_VISIBLE_DEVICES.")
    if len(gpus) > 1:
        raise ValueError("Set GPU_UUID to one of the visible physical GPU UUIDs.")
    return gpus[0] if gpus else None


def verify_gpu_idle(gpu, config):
    strict = config["stage"] in {"Pilot", "Full"} or config.get("optimizer_update_limit") is not None
    try:
        processes = nvidia_query("compute-apps", "gpu_uuid,pid")
        if strict and any(len(item) != 2 or not item[0].startswith("GPU-") or not item[1].isdigit()
                          for item in processes):
            raise ValueError("Unrecognized NVIDIA compute process listing.")
        busy = [pid for device, pid in processes if device == gpu["uuid"] and pid != str(os.getpid())]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if strict:
            raise RuntimeError("Cannot verify that the GPU is idle for this controlled run.") from error
        print(f"External GPU occupancy unavailable: {error}")
        busy = []
    if busy:
        raise RuntimeError(f"GPU {gpu['uuid']} already has compute process(es): {', '.join(busy)}")
    if config["stage"] == "Pilot":
        minimum_mib = {"unet": 3000, "dnanet": 6000, "segformer": 2048}[config["model"]]
        free_mib = {device: int(free) for device, free in nvidia_query("gpu", "uuid,memory.free")}[gpu["uuid"]]
        print(f"Pilot GPU Guard · {free_mib} MiB free · minimum {minimum_mib} MiB.", flush=True)
        if free_mib < minimum_mib:
            raise RuntimeError(f"Pilot requires at least {minimum_mib} MiB free for {config['model']}.")


def project_paths(project, environment, drive_project=None, *, drive_mount=None, pilot=False):
    project = Path(project).resolve()
    mount = Path(drive_mount or os.getenv("IRSTD_DRIVE_MOUNT") or "/content/drive").resolve()
    persistent = Path(drive_project or mount / "MyDrive/IRSTD-Research") if environment == "Colab" else project
    assets = Path(os.getenv("IRSTD_ASSET_ROOT") or project).resolve()
    return {name: str(Path(value).resolve()) for name, value in {
        "project_root": project, "asset_root": assets, "drive_mount": mount,
        "dataset_root": os.getenv("IRSTD_DATASET_ROOT") or assets / "data/raw/IRDST/IRDST_real",
        "manifest": (assets / "data/processed/irdst_pilot_s2026.csv" if pilot else
                     os.getenv("IRSTD_MANIFEST") or assets / "data/processed/irdst_real_splits.csv"),
        "output_root": os.getenv("IRSTD_OUTPUT_ROOT") or persistent / "outputs",
        "checkpoint_root": os.getenv("IRSTD_CHECKPOINT_ROOT") or persistent / "checkpoints",
    }.items()}


def ordered_queue(rows, profile, environment):
    if profile not in (*ENVIRONMENTS, "Hybrid") or environment not in ENVIRONMENTS:
        raise ValueError("Select Local, Colab or Hybrid and a supported current environment.")
    if profile != "Hybrid" and profile != environment:
        raise ValueError(f"The {profile} queue must run in {profile}; current runtime is {environment}.")
    seen = set()
    for row in rows:
        if (type(row["enabled"]) is not bool or type(row["order"]) is not int or row["order"] < 1
                or row["model"] not in MODELS or row["environment"] not in ENVIRONMENTS):
            raise ValueError(f"Invalid queue row: {row}")
        for key in ("experiment", "run_id"):
            value = row[key]
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
                raise ValueError(f"Invalid {key}: {value!r}")
        run_id = row["run_id"].lower()
        if run_id in seen:
            raise ValueError(f"Use a unique run ID across both queues: {run_id}")
        seen.add(run_id)
        _, _, default_experiment, variant = MODELS[row["model"]]
        if (row["preprocessing"] != "IR" or row["experiment"] in {"E02", "E03", "E04", "E05"}
                or (variant and row["experiment"] != default_experiment)
                or row["stage"] not in STAGES or row["resume"] not in {"new", "auto", "required"}):
            raise ValueError(f"Unsupported stage, preprocessing, experiment or resume mode for {run_id}.")
        if (type(row["authorize_training"]) is not bool or type(row["retry_failed"]) is not bool
                or any(type(row[key]) is not int or row[key] < 1
                       for key in ("physical_batch_size", "accumulation_steps"))
                or type(row["seed"]) is not int or not 0 <= row["seed"] < 2**32 - 1024
                or (row["max_epochs"] is not None and type(row["max_epochs"]) is not int)):
            raise ValueError(f"Invalid authorization or numerical settings for {run_id}.")
        weight = row.get("pos_weight", 1.0)
        if ("pos_weight" in row and variant
                or type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"Invalid segmentation pos_weight for {run_id}.")
        limit = row.get("optimizer_update_limit")
        if limit is not None and (type(limit) is not int or limit not in (75, 150, 300)
                                  or row["stage"] != "Overfit" or row["environment"] != "Local"
                                  or row["seed"] != 2026 or row["max_epochs"] != 50
                                  or (row["physical_batch_size"], row["accumulation_steps"]) != (1, 4)
                                  or (limit > 75 and row["resume"] != "required")
                                  or (limit == 300 and row["model"] not in {"U-Net", "SegFormer-B0"})):
            raise ValueError(f"Invalid controlled Overfit settings for {run_id}.")
    return sorted((row for row in rows if row["enabled"] and row["environment"] == environment),
                  key=lambda row: row["order"])


def controlled_overfit_rows(*, authorize_training=False, continuation_ids=(), continuation_limit=150):
    matrix = (
        ("U-Net", "E01", "overfit-unet-pw1-s2026", 1.0),
        ("U-Net", "E01", "overfit-unet-pw1000-s2026", 1000.0),
        ("SegFormer-B0", "E01", "overfit-segformer-b0-pw1-s2026", 1.0),
        ("SegFormer-B0", "E01", "overfit-segformer-b0-pw1000-s2026", 1000.0),
        ("YOLO26n Y01", "Y01", "overfit-yolo26n-y01-s2026", None),
        ("YOLO26n-P2 Y02", "Y02", "overfit-yolo26n-p2-y02-s2026", None),
    )
    ids = set(continuation_ids)
    if (type(continuation_limit) is not int or continuation_limit not in (150, 300)
            or (continuation_limit == 300 and (not ids or ids - {entry[2] for entry in matrix[:4]}))):
        raise ValueError("A 300-update continuation requires explicit U-Net or SegFormer-B0 run IDs.")
    if ids - {entry[2] for entry in matrix}:
        raise ValueError("Continuation requires explicit run IDs from the controlled matrix.")
    for first, second in ((matrix[0][2], matrix[1][2]), (matrix[2][2], matrix[3][2])):
        if (first in ids) != (second in ids):
            raise ValueError("Continue both arms of a controlled segmentation pair together.")
    return [
        dict(order=order, enabled=True, model=model, experiment=experiment, run_id=run_id,
             environment="Local", stage="Overfit", preprocessing="IR", seed=2026,
             physical_batch_size=1, accumulation_steps=4, max_epochs=50,
             optimizer_update_limit=continuation_limit if ids else 75, resume="required" if ids else "auto",
             retry_failed=False, authorize_training=authorize_training, full_authorization=None)
        | ({"pos_weight": weight} if weight is not None else {})
        for order, (model, experiment, run_id, weight) in enumerate(matrix, 1)
        if not ids or run_id in ids
    ]


def pilot_rows(*, authorize_training=False, resume="auto", retry_failed=False):
    architectures = (("U-Net", "unet", "Local"), ("DNANet", "dnanet", "Colab"),
                     ("SegFormer-B0", "segformer-b0", "Local"))
    return [
        dict(order=2 * index + arm + 1, enabled=True, model=model, experiment="E01",
             run_id=f"pilot-{slug}-pw{weight}-s2026", environment=environment, stage="Pilot",
             preprocessing="IR", seed=2026, physical_batch_size=1, accumulation_steps=4, max_epochs=4,
             pos_weight=float(weight), resume=resume, retry_failed=retry_failed,
             authorize_training=authorize_training, full_authorization=None)
        for index, (model, slug, environment) in enumerate(architectures)
        for arm, weight in enumerate((1, 1000))
    ]


def pilot_preflight(queue, paths):
    """Verify staged assets and compile the actual runner-adapted notebooks on CPU."""
    import pilot_data

    summary = pilot_data.verify_assets(paths["manifest"], paths["dataset_root"])
    reports = []
    with TemporaryDirectory(prefix="irstd-pilot-preview-") as temporary:
        target = Path(temporary) / "prepared.ipynb"
        for row in queue:
            name, slug, _, _ = MODELS[row["model"]]
            source = Path(paths["project_root"]) / "notebooks" / name
            RunAdapter().prepare(source, target, row)
            for cell in read_json(target)["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), str(source), "exec")
            scope = Path(slug, "pilot", row["experiment"], row["run_id"])
            reports.append({"run_id": row["run_id"], "environment": row["environment"],
                            "pos_weight": row["pos_weight"], "compiled": True,
                            "output": str(Path(paths["output_root"]) / scope),
                            "checkpoint": str(Path(paths["checkpoint_root"]) / scope)})
    return summary, reports


def dnanet_extension_rows(*, authorize_training=False, retry_failed=False):
    from training_state import DNANET_EXTENSION_EPOCHS, DNANET_EXTENSION_IDS

    return [
        row | {"run_id": DNANET_EXTENSION_IDS[int(row["pos_weight"])], "max_epochs": DNANET_EXTENSION_EPOCHS}
        for row in pilot_rows(authorize_training=authorize_training, resume="required", retry_failed=retry_failed)
        if row["model"] == "DNANet"
    ]


def colab_rows(models, run_ids, *, stage, physical_batch_size, accumulation_steps, max_epochs,
               resume, retry_failed, authorize_training, full_authorizations):
    models = [value.strip() for value in models.split(",")]
    run_ids = [value.strip() for value in run_ids.split(",")]
    if len(models) != len(run_ids) or any(model not in MODELS for model in models):
        raise ValueError(f"Enter one run ID per model. Available models: {', '.join(MODELS)}.")
    allowed_epochs = {"Implementation": {0}, "Smoke": {0, 1}, "Overfit": range(51),
                      "Pilot": {0, 3, 4, 5}, "Full": {0, 50}}
    if type(max_epochs) is not int or max_epochs not in allowed_epochs.get(stage, ()):
        raise ValueError(f"Invalid epoch limit for {stage}. Use 0 for the stage default.")
    full_ids = set()
    if stage == "Full":
        full_ids = {value.strip() for value in full_authorizations.split(",") if value.strip()}
    if full_ids - set(run_ids):
        raise ValueError("Full authorization must list exact run IDs from this queue.")
    return [
        dict(order=order, enabled=True, model=model, experiment=MODELS[model][2], run_id=run_id,
             environment="Colab", stage=stage, preprocessing="IR", seed=2026,
             physical_batch_size=physical_batch_size, accumulation_steps=accumulation_steps,
             max_epochs=max_epochs or STAGE_DEFAULT_EPOCHS[stage], resume=resume, retry_failed=retry_failed,
             authorize_training=authorize_training, full_authorization=run_id if run_id in full_ids else None)
        for order, (model, run_id) in enumerate(zip(models, run_ids), start=1)
    ]


def check_authorization(row):
    if row["stage"] != "Implementation" and row["authorize_training"] is not True:
        raise PermissionError(f"{row['run_id']} requires authorize_training=True.")
    if row["stage"] == "Full":
        from e01_full_protocol import effective_config

        effective_config(row, MODELS[row["model"]][1])
    if row["stage"] == "Pilot":
        identity = run_identity(row)
        if any(identity == run_identity(item) and item["environment"] == row["environment"] for item in pilot_rows()):
            return
        if row["resume"] != "required" or not any(
            identity == run_identity(item) and item["environment"] == row["environment"]
            for item in dnanet_extension_rows()
        ):
            raise ValueError("Use the fixed Pilot matrix or the paired DNANet extension with required resume.")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def state_directory(paths, row):
    directory = Path(paths["output_root"]) / "experiment_runner" / row["run_id"].lower()
    limit = row.get("optimizer_update_limit")
    return directory if limit is None else directory / f"step-{limit:03d}"


def status_view(paths, row):
    state = state_directory(paths, row) / "status.json"
    record = read_json(state) if state.is_file() else {"status": "Pending"}
    return {**record, **{key: row[key] for key in ("model", "experiment", "run_id", "environment", "stage")}}


def verify_paths(paths, environment):
    project = Path(paths["project_root"])
    for path in (project / "EXPERIMENT_PROTOCOL.md", project / "notebooks/02_Preprocessing.ipynb",
                 project / "notebooks/model_reporting.py", project / "notebooks/training_state.py",
                 Path(paths["manifest"])):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not Path(paths["dataset_root"]).is_dir():
        raise FileNotFoundError(paths["dataset_root"])
    output, checkpoints = (Path(paths[name]).resolve() for name in ("output_root", "checkpoint_root"))
    if output.is_relative_to(checkpoints) or checkpoints.is_relative_to(output):
        raise ValueError("Use separate output and checkpoint trees.")
    if environment == "Colab":
        mount = Path(paths["drive_mount"])
        if not mount.is_mount() or not (mount / "MyDrive").is_dir():
            raise FileNotFoundError(f"Run Colab Setup and mount Drive at {mount}.")
        if any(root == mount or not root.is_relative_to(mount) for root in (output, checkpoints)):
            raise ValueError("Colab outputs and checkpoints must use the mounted Drive.")


class RunAdapter(ast.NodeTransformer):
    """Adapt only the resolver boundary and native completion marker."""

    def __init__(self):
        self.configuration = None
        self.markers = 0

    def visit_BinOp(self, node):
        if (isinstance(node.op, ast.Div) and isinstance(node.left, ast.Name)
                and node.left.id in {"checkpoint_dir", "CHECKPOINT_DIR"}
                and isinstance(node.right, ast.Constant) and node.right.value == "complete.json"):
            self.markers += 1
            return ast.copy_location(ast.Name(id="RUNNER_PENDING_COMPLETE", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def prepare(self, source, target, row):
        notebook = read_json(source)
        variant = MODELS[row["model"]][3]
        parameters = {key: row[key] for key in SETTINGS}
        parameters.update({key: row[key] for key in OPTIONAL_SETTINGS if key in row})
        if variant:
            parameters["model_variant"] = variant
        cells, seeded, reports = [], False, False
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            cell["outputs"], cell["execution_count"] = [], None
            tree = ast.parse("".join(cell["source"]), filename=str(source))
            previous = self.markers
            self.visit(tree)
            changed = self.markers != previous
            for index, statement in enumerate(tree.body):
                if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                    continue
                target_node = statement.targets[0]
                if isinstance(target_node, ast.Name) and target_node.id == "SEED" and not seeded:
                    statement.value = ast.Constant(row["seed"])
                    seeded = changed = True
                if isinstance(target_node, ast.Name) and target_node.id == "evaluation_reports" and not reports:
                    validation_only = (
                        "evaluation_inputs = {key: {'Validation': value['Validation']} "
                        "for key, value in evaluation_inputs.items() if 'Validation' in value}"
                        if variant else
                        "evaluation_inputs = {key: value for key, value in evaluation_inputs.items() "
                        "if key == 'Validation'}"
                    )
                    tree.body[index:index] = ast.parse(validation_only).body
                    reports = changed = True
                    break
                if (isinstance(target_node, ast.Tuple)
                        and [getattr(item, "id", None) for item in target_node.elts]
                        == ["TRAINING", "TRAIN_OUTPUT", "CHECKPOINT_DIR"]
                        and isinstance(statement.value, ast.Call)
                        and ast.unparse(statement.value.func) == "training.resolve_config"):
                    if self.configuration is not None:
                        raise ValueError("Expected one model configuration boundary.")
                    tree.body[index:index] = ast.parse(
                        f"TRAINING.update({parameters!r})\nOUT = OUT / TRAINING['run_id'].lower()"
                    ).body
                    self.configuration = len(cells)
                    changed = True
                    break
            if changed:
                cell["source"] = ast.unparse(tree)
            cells.append(cell)
        if self.configuration is None or self.markers != 2 or not seeded or not reports:
            raise ValueError(f"Review the configuration, reporting and completion hooks in {source.name}.")
        target.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
        return self.configuration


def owner_matches(output, checkpoint, config, checksum):
    import training_state as training

    owner = read_json(checkpoint / "run.json")
    portable = training.portable_config(config)
    stored = training.portable_config(owner["config"])
    # These notebook-defined fields are added after the runner's resolver boundary.
    notebook_fields = {"architecture", "initialization"} | {
        "dnanet": {"supervision_weights"},
        "yolo": {"native_loss", "native_packages"},
    }.get(config["model"], set())
    if (owner["manifest_sha256"] != checksum
            or {key: value for key, value in stored.items() if key in portable or key not in notebook_fields}
            != portable):
        raise ValueError("Existing run configuration or manifest differs.")
    # The native open_run creates this second marker before training. It can repair a missing copy.
    output_owner = output / "run_owner.json"
    if output_owner.is_file() and read_json(output_owner) != owner:
        raise ValueError("Output and checkpoint ownership differ.")
    return owner


def extension_paths(paths, row):
    scope = Path("dnanet", "pilot", row["experiment"], row["run_id"])
    return Path(paths["output_root"]) / scope, Path(paths["checkpoint_root"]) / scope


def verify_extension_owner(paths, row, output, checkpoint, config, checksum):
    lineage = read_json(Path(paths["project_root"]) / EXTENSION_LINEAGE)
    arm, = [arm for arm in lineage["arms"] if arm["run_id"] == row["run_id"]]
    owner = owner_matches(output, checkpoint, config, checksum)
    if (owner != read_json(output / "run_owner.json")
            or owner["lineage"] != {key: value for key, value in arm.items() if key not in STAGED_LINEAGE_FIELDS}
            or owner["config"] != (arm["parent_config"] | {"run_id": row["run_id"], "max_epochs": 8})
            or arm["manifest_sha256"] != checksum
            or any(owner["config"][key] != row[key] for key in
                   ("experiment", "run_id", "stage", "physical_batch_size", "accumulation_steps",
                    "max_epochs", "seed", "pos_weight"))
            or owner["config"]["model"] != "dnanet"
            or owner["config"]["preprocessing"]["input"] != row["preprocessing"]):
        raise ValueError("Child owner differs from the staged lineage and fixed parent configuration.")
    return owner, arm


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def history_matches(saved, exported):
    return len(saved) == len(exported) and all(
        set(state) == set(row) and all(
            row[key] == ("" if value is None else str(value)) for key, value in state.items()
        ) for state, row in zip(saved, exported)
    )


def load_extension_checkpoint(path, config, checksum):
    import training_state as training
    import torch

    with ZipFile(path) as archive:
        corrupted = archive.testzip()
        if corrupted is not None:
            raise ValueError(f"{path.name}: checkpoint archive CRC failed for {corrupted}.")
    state = training.load_checkpoint(path)
    try:
        training.validate_checkpoint(state, config, checksum)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error
    model = state["model"]
    optimizer = state["optimizer"]["state"]
    rng = state["rng"]
    if (not model or not optimizer or not state["scheduler"] or not state["scaler"]
            or set(rng) != {"python", "numpy", "torch_cpu", "torch_cuda"}
            or not rng["python"] or not rng["numpy"] or len(rng["torch_cuda"]) != 1
            or any(tensor.dtype != torch.uint8 or tensor.numel() == 0
                   for tensor in (rng["torch_cpu"], *rng["torch_cuda"]))
            or any(not torch.isfinite(tensor).all().item() for tensor in model.values())
            or any(set(value) != {"step", "exp_avg", "exp_avg_sq"} or
                   any(not torch.isfinite(tensor).all().item() for tensor in value.values())
                   for value in optimizer.values())):
        raise ValueError(f"{path.name}: incomplete or invalid DNANet training payload.")
    return state


def verify_extension_exports(output, checkpoint, config, checksum, rows, *, sampling, recover_latest=False):
    import training_state as training

    original = tuple(i / 100 for i in range(5, 100, 5))
    expanded = original + training.DNANET_EXTENSION_THRESHOLDS
    last_epoch = int(rows[-1]["epoch"])
    for row in rows[4:]:
        epoch = int(row["epoch"])
        snapshot = checkpoint / f"epoch-{epoch:02d}.pt"
        if not snapshot.exists() and recover_latest and epoch == last_epoch:
            snapshot = checkpoint / "last.pt"
        state = load_extension_checkpoint(snapshot, config, checksum)
        if (state["completed_epoch"] != epoch or training.verify_extension_progress(state) != 128 * epoch
                or state["sampling"] != (sampling | {"completed_epoch": epoch})
                or not (state["history"] == rows[:epoch] if isinstance(row["epoch"], int)
                        else history_matches(state["history"], rows[:epoch]))):
            raise ValueError(f"Epoch snapshot disagrees with the committed history: {snapshot}")
        del state
        directory = output / "validation" / "epochs" / f"epoch-{epoch:02d}"
        tables = []
        for name, thresholds in (("original_grid", original), ("expanded_grid", expanded)):
            with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as file:
                points = list(csv.DictReader(file))
            if (tuple(float(point["threshold"]) for point in points) != thresholds
                    or any(point["tolerance_px"] != "3" for point in points)
                    or float(points[original.index(0.5)]["object_f1"]) != float(row["val_object_f1"])):
                raise ValueError(f"Invalid {name} epoch-{epoch:02d} metrics.")
            tables.append(points)
        if tables[0] != tables[1][:len(original)]:
            raise ValueError(f"Grid metrics disagree at shared thresholds, epoch {epoch}.")
        operating = read_rows(directory / "operating_points.csv")
        expected = []
        for grid, points in zip(("original", "expanded"), tables, strict=True):
            for limit in (0.0, 0.01, 0.10, 0.50, 1.00):
                for objective, secondary in (("pd", "object_f1"), ("object_f1", "pd")):
                    best = min((point for point in points if float(point["fppi"]) <= limit), default={},
                               key=lambda point: (-float(point[objective]), -float(point[secondary]),
                                                  float(point["fppi"]), float(point["threshold"])))
                    expected.append({"grid": grid, "fppi_limit": str(limit), "objective": objective,
                                     "available": str(bool(best)), **best})
        if len(operating) != len(expected) or any(
            {key for key, value in actual.items() if value} != {key for key, value in wanted.items() if value}
            or any(actual[key] != value and (key in {"grid", "objective", "available"}
                                            or float(actual[key]) != float(value))
                   for key, value in wanted.items() if value)
            for actual, wanted in zip(operating, expected)
        ):
            raise ValueError(f"Invalid operating points for epoch {epoch}.")


def verify_extension_report(output, checkpoint, owner, checksum, metadata, complete, rows):
    import training_state as training

    config = owner["config"]
    training.validate_checkpoint(metadata, config, checksum)
    selection = metadata["sampling"]
    epoch = len(rows)
    last = load_extension_checkpoint(checkpoint / "last.pt", config, checksum)
    if (training.verify_extension_progress(last) != complete["global_optimizer_step"]
            or last["sampling"] != (selection | {"completed_epoch": epoch})
            or not history_matches(last["history"], rows)
            or any(last["progress"][key] != complete[key] for key in last["progress"])):
        raise ValueError("last.pt disagrees with the final history, selection or completion marker.")
    del last

    digest = training.manifest_digest
    if digest(checkpoint / "last.pt") != digest(checkpoint / f"epoch-{epoch:02d}.pt"):
        raise ValueError("last.pt differs from the final epoch snapshot.")
    best_epoch = complete["best_epoch"]
    if best_epoch >= 5 and digest(checkpoint / "best.pt") != digest(checkpoint / f"epoch-{best_epoch:02d}.pt"):
        raise ValueError("best.pt differs from the selected epoch snapshot.")

    validation = output / "validation"
    point = read_json(validation / "operating_point.json")
    evaluation = read_json(validation / "evaluation_metadata.json")
    if (point["selected_on"] != "Validation" or point["tolerance_px"] != config["tolerance_px"]
            or evaluation["threshold_grid"] != [i / 100 for i in range(5, 100, 5)]
            or evaluation["localization_tolerances_px"] != [1, 3, 5]):
        raise ValueError("Final Validation evaluation does not use the approved grids.")
    selected = read_rows(validation / "selected_threshold_metrics.csv")
    objects = read_rows(validation / "object_detection.csv")
    if (objects != selected or [int(item["tolerance_px"]) for item in selected] != [1, 3, 5]
            or any(float(item["threshold"]) != point["threshold"] for item in selected)):
        raise ValueError("Final object metrics disagree with the selected operating point.")
    primary = selected[1]
    by_image = read_rows(validation / "object_counts_by_image.csv")
    if ([item["image_id"] for item in by_image] != selection["validation_ids"]
            or any(sum(int(item[key]) for item in by_image) != int(primary[key])
                   for key in ("tp", "fp", "fn", "ground_truth_objects"))
            or int(primary["fp"]) / len(by_image) != float(primary["fppi"])):
        raise ValueError("Final per-image counts disagree with the frozen Validation sample or metrics.")
    pixel, = read_rows(validation / "pixel_metrics.csv")
    saved_pixel = read_json(validation / "selected_pixel_metrics.json")
    if (float(pixel["threshold"]) != point["threshold"]
            or any(float(pixel[key]) != saved_pixel[key] for key in saved_pixel)):
        raise ValueError("Final pixel metrics disagree with the selected operating point.")
    sweep = read_rows(validation / "object_threshold_points.csv")
    if [(float(item["threshold"]), int(item["tolerance_px"])) for item in sweep] != [
        (threshold, tolerance) for threshold in evaluation["threshold_grid"] for tolerance in (1, 3, 5)
    ]:
        raise ValueError("Final Validation report sweep is incomplete.")
    for item in selected:
        match, = [candidate for candidate in sweep if float(candidate["threshold"]) == point["threshold"]
                  and candidate["tolerance_px"] == item["tolerance_px"]]
        if any(item[key] != match[key] for key in match.keys() & item.keys()):
            raise ValueError("Final Validation results disagree with the saved sweep.")
    if best_epoch >= 5:
        grid = read_rows(validation / "epochs" / f"epoch-{best_epoch:02d}" / "original_grid.csv")
        match, = [item for item in grid if float(item["threshold"]) == point["threshold"]]
        if any(match[key] != item[key] for item in (primary, pixel) for key in match.keys() & item.keys()):
            raise ValueError("Final Validation results disagree with the selected epoch's saved grid.")

    profile = read_json(output / "training_profile.json")
    measurements = read_json(output / "efficiency_measurements.json")
    efficiency = {item["metric"]: item for item in read_rows(output / "computational_efficiency.csv")}
    if (not profile or set(measurements) != {"checkpoint_size_bytes", "training_time_per_epoch_s",
                                             "training_peak_allocated_mib", "training_peak_reserved_mib"}
            or measurements["checkpoint_size_bytes"]["value"] != (checkpoint / "best.pt").stat().st_size
            or any(not math.isfinite(item["value"]) or float(efficiency[key]["value"]) != item["value"]
                   for key, item in measurements.items())):
        raise ValueError("Resource report disagrees with the measured values.")
    for directory, names in (
        (output, ("learning_common.png", "learning_losses.png", "learning_segmentation.png")),
        (validation, ("common_fppi_points.csv", "pixel_pr_points.csv", "pixel_pr_summary.csv",
                      "pixel_classification.csv", "pixel_confusion_counts.csv", "pixel_confusion_normalized.csv",
                      "target_outcomes.csv", "target_subgroups.csv", "false_positive_summary.csv",
                      "false_positive_locations.csv", "qualitative_examples.csv",
                      "object_pr_froc.png", "pixel_pr.png", "object_detection_counts.png",
                      "object_threshold_metrics.png", "pixel_confusion.png")),
    ):
        for name in names:
            if (directory / name).stat().st_size == 0:
                raise ValueError(f"Empty DNANet report artifact: {directory / name}")


def artifacts(output, checkpoint, config, checksum, marker, *, previous_files=None):
    import training_state as training

    owner = owner_matches(output, checkpoint, config, checksum)
    if read_json(output / "run_owner.json") != owner:
        raise ValueError("Output and checkpoint ownership differ.")
    files = {}
    for name in ("last.pt", "best.pt"):
        stat = (checkpoint / name).stat()
        if stat.st_size == 0:
            raise ValueError(f"{name} is empty.")
        files[name] = [stat.st_size, stat.st_mtime_ns]
    with (output / "history.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or [int(row["epoch"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("History is missing completed epochs.")
    complete = read_json(marker)
    limit = config.get("optimizer_update_limit")
    latest_phase = True
    diagnostic_status = {}
    if limit is not None:
        latest_step = int(rows[-1]["global_optimizer_step"])
        if latest_step < limit or complete.get("global_optimizer_step") != limit:
            raise ValueError("Controlled Overfit stopped before its exact update budget.")
        rows = rows[:limit // 3]
        if any(int(row["global_optimizer_step"]) != 3 * int(row["epoch"]) for row in rows):
            raise ValueError("Controlled Overfit history has an inconsistent update count.")
        # The current last.pt and best.pt may already describe the continuation.
        latest_phase = latest_step == limit
        passed_steps = []
        for step in training.OVERFIT_MILESTONES:
            if step <= limit:
                snapshot = read_json(output / "diagnostics" / f"step-{step:03d}.json")
                if snapshot["global_optimizer_step"] != step or snapshot["pilot_authorized"] is not False:
                    raise ValueError("Controlled Overfit diagnostic snapshot disagrees with the run.")
                if snapshot["diagnostic_target_met"]:
                    passed_steps.append(step)
        diagnostic_status = {"global_optimizer_step": limit, "diagnostic_passing_steps": passed_steps,
                             "pilot_authorized": False}
    best = complete["best_epoch"]
    metadata = read_json(output / "history_metadata.json")
    scope = "/".join(config[key] for key in ("model", "stage", "experiment", "run_id"))
    metric = complete["best_metric"]
    scores = [float(row["val_object_f1"]) for row in rows]
    label = "Train subset (Overfit)" if config["stage"] == "Overfit" else "Validation"
    if (any(not 0 <= score <= 1 for score in scores) or not 1 <= best <= len(rows)
            or best != scores.index(max(scores)) + 1
            or complete["checkpoint_id"] != f"{scope}/best-epoch-{best}"
            or any(row["evaluation_label"] != label for row in rows)
            or (latest_phase and best != metadata["best_checkpoint_epoch"])
            or not math.isclose(metric, scores[best - 1])
            or (limit is None and (len(rows) > config["max_epochs"]
                or (len(rows) != config["max_epochs"] and not complete["early_stopped"])))):
        raise ValueError("Completion marker disagrees with the committed history.")
    run_metadata = read_json(output / "run_metadata.json")
    for name in ("training_profile.json", "efficiency_measurements.json"):
        read_json(output / name)
    if config["stage"] == "Pilot":
        selection = run_metadata["sampling"]
        extension = config["run_id"] in training.DNANET_EXTENSION_IDS.values()
        expected_epochs = training.DNANET_EXTENSION_EPOCHS if extension else 4
        if (len(rows) != expected_epochs or len(selection["train_ids"]) != 512 or len(selection["validation_ids"]) != 128
                or not re.fullmatch("[a-f0-9]{64}", selection["initial_model_sha256"])
                or any(int(row["train_images"]) != 512 or int(row["val_images"]) != 128
                       or not re.fullmatch("[a-f0-9]{64}", row["train_order_sha256"]) for row in rows)
                or not (output / "validation/common_fppi_points.csv").is_file()):
            raise ValueError("Pilot completion requires the declared epochs, frozen IDs and the FPPI comparison.")
        if extension and (complete["global_optimizer_step"] != 128 * expected_epochs
                          or any(int(row["global_optimizer_step"]) != 128 * int(row["epoch"])
                                 or int(row["amp_overflows"]) != 0 for row in rows)
                          or any(not (checkpoint / f"epoch-{epoch:02d}.pt").is_file()
                                 for epoch in range(5, expected_epochs + 1))):
            raise ValueError("DNANet continuation requires 128 successful updates per epoch and each epoch snapshot.")
        if extension:
            # The runner's resolver boundary precedes the notebook's model fields.
            # The owner has already been matched to the runner and both on-disk markers.
            verify_extension_exports(output, checkpoint, owner["config"], checksum, rows, sampling=selection)
            verify_extension_report(output, checkpoint, owner, checksum, run_metadata, complete, rows)
        diagnostic_status = {"global_optimizer_step": complete["global_optimizer_step"],
                             "amp_overflows": sum(int(row["amp_overflows"]) for row in rows)}
    if config["stage"] != "Overfit":
        evaluation = read_json(output / "validation/evaluation_metadata.json")
        point = read_json(output / "validation/operating_point.json")
        if (evaluation["split"] != "Validation" or point["checkpoint_id"] != complete["checkpoint_id"]
                or evaluation["checkpoint_id"] != complete["checkpoint_id"]
                or evaluation["operating_point"] != point
                or (output / "validation/object_detection.csv").stat().st_size == 0):
            raise ValueError("Validation results disagree with the completed checkpoint.")
    if latest_phase and (previous_files != files or config["run_id"] in training.DNANET_EXTENSION_IDS.values()):
        for name, epoch in (("last.pt", len(rows)), ("best.pt", best)):
            state = training.load_checkpoint(checkpoint / name)
            training.validate_checkpoint(state, owner["config"], checksum)
            if (state["completed_epoch"] != epoch or state["progress"]["best_metric"] != metric
                    or (limit is not None and state["global_optimizer_step"] != 3 * epoch)):
                raise ValueError(f"{name} disagrees with the completion marker.")
            del state
    return {"last_epoch": len(rows), "best_val_f1": None if config["stage"] == "Overfit" else metric,
            "last_checkpoint": True, "best_checkpoint": True, "checkpoint_files": files, **diagnostic_status}


def inspect_extension_run(row, paths):
    """Verify the committed state without executing notebook cells or acquiring write locks."""
    import pilot_data
    import training_state as training

    output, checkpoint = extension_paths(paths, row)
    config = read_json(checkpoint / "run.json")["config"]
    manifest = pilot_data.load_manifest(paths["manifest"])
    checksum = pilot_data.PILOT_SHA256
    owner, arm = verify_extension_owner(paths, row, output, checkpoint, config, checksum)
    last = load_extension_checkpoint(checkpoint / "last.pt", owner["config"], checksum)
    steps = training.verify_extension_progress(last)
    epoch = last["completed_epoch"]
    selection = {key: value for key, value in last["sampling"].items() if key != "completed_epoch"}
    train_ids = [item["image_id"] for item in manifest if item["pilot_role"] == "train"]
    val_ids = [item["image_id"] for item in manifest if item["pilot_role"] == "validation"]
    if (selection != {"train_ids": train_ids, "validation_ids": val_ids,
                      "train_indices": list(range(len(train_ids))), "scoring_indices": list(range(len(val_ids))),
                      "seed": config["seed"], "scheme": config["sampling_version"], "scoring_split": "Validation",
                      "initial_model_sha256": arm["initial_model_sha256"]}
            or [item["train_order_sha256"] for item in last["history"][:4]] != arm["parent_order_and_flip_hashes"]
            or (last["config"]["resume"], last["config"]["workers"], last["config"]["pin_memory"])
               != ("required", 0, True)
            or not training.runtime_matches(arm["required_runtime"], last["runtime"])):
        raise ValueError("Committed DNANet state differs from the fixed sampling, lineage or runtime.")
    if epoch == 4 and pilot_data.digest(checkpoint / "last.pt") != arm["staged_checkpoint_sha256"]["last.pt"]:
        raise ValueError("Staged last.pt SHA-256 differs from the verified parent transfer.")
    best_epoch = last["progress"]["best_epoch"]
    if best_epoch <= 4:
        best = load_extension_checkpoint(checkpoint / "best.pt", config, checksum)
        if (pilot_data.digest(checkpoint / "best.pt") != arm["staged_checkpoint_sha256"]["best.pt"]
                or best["completed_epoch"] != arm["parent_best_epoch"] or best["completed_epoch"] != best_epoch
                or best["global_optimizer_step"] != 128 * best_epoch
                or best["progress"]["best_metric"] != last["progress"]["best_metric"]
                or best["history"] != last["history"][:best_epoch]
                or best["sampling"] != (selection | {"completed_epoch": best_epoch})):
            raise ValueError("Inherited best.pt differs from the verified parent transfer.")
    if epoch < 8 and epoch > 4:
        verify_extension_exports(output, checkpoint, config, checksum, last["history"],
                                 sampling=selection, recover_latest=True)
        if best_epoch >= 5:
            snapshot = checkpoint / f"epoch-{best_epoch:02d}.pt"
            if not snapshot.exists() and best_epoch == epoch:
                snapshot = checkpoint / "last.pt"
            digest = pilot_data.digest(snapshot)
            if not any(candidate.is_file() and pilot_data.digest(candidate) == digest for candidate in
                       (checkpoint / "best.pt", checkpoint / "best.pending.pt", checkpoint / "last.pt")
                       if candidate.name != "last.pt" or best_epoch == epoch):
                raise ValueError("No pending or committed best checkpoint matches the selected epoch.")
    del last
    marker = checkpoint / "complete.json"
    pending = checkpoint / ".runner-complete.pending.json"
    status = status_view(paths, row)
    if epoch < 8 and (marker.exists() or pending.exists() or status["status"] == "Completed"):
        raise ValueError("Completion metadata exists before the committed training reached epoch 8.")
    if marker.exists() and pending.exists():
        raise ValueError("Conflicting DNANet completion markers.")
    result = {"run_id": row["run_id"], "status": status["status"], "completed_epoch": epoch,
              "optimizer_step": steps, "next_epoch": epoch + 1 if epoch < 8 else None, "best_epoch": best_epoch,
              "updates_executed": 0, "action": "resume" if epoch < 8 else "review_missing_reports"}
    if epoch == 8 and (marker.exists() or pending.exists()):
        result["artifacts"] = artifacts(output, checkpoint, config, checksum,
                                        marker if marker.exists() else pending)
        result["action"] = "skip" if marker.exists() and status["status"] == "Completed" else "finalize"
    if status["status"] == "Completed" and result["action"] != "skip":
        raise ValueError("Completed status requires a verified final marker.")
    return result


def finalize_extension_run(row, paths):
    """Promote verified reports and checkpoints without training or inference."""
    import training_state as training

    output, checkpoint = extension_paths(paths, row)
    directory = state_directory(paths, row)
    locks = Path(paths["checkpoint_root"]) / ".experiment_runner"
    with (training.run_lock(locks / row["run_id"].lower()), training.run_lock(directory),
          training.run_lock(checkpoint), training.run_lock(output)):
        result = inspect_extension_run(row, paths)
        previous = status_view(paths, row)
        identity = run_identity(row)
        if previous.get("identity", identity) != identity:
            raise ValueError("This run ID belongs to a different queue configuration.")
        if result["action"] == "skip":
            return result
        if result["action"] != "finalize":
            raise ValueError(f"{row['run_id']}: finalization needs epoch 8 and its saved evaluation reports.")
        marker = checkpoint / "complete.json"
        if not marker.exists():
            os.replace(checkpoint / ".runner-complete.pending.json", marker)
        record = {key: row[key] for key in ("model", "experiment", "run_id", "environment", "stage")}
        record.update(result["artifacts"], status="Completed", identity=identity, action="Finalize",
                      manifest_sha256=training.manifest_digest(paths["manifest"]), checkpoint_dir=str(checkpoint),
                      completion_time=now(), recovery_optimizer_updates=0, recovery_inference_batches=0,
                      previous_attempt={key: value for key, value in previous.items() if key != "identity"})
        training.write_json(directory / "status.json", record)
        return {**result, "status": "Completed", "action": "finalized"}


def implementation_artifacts(output):
    def failed_checks(checks):
        return any(details.get("status") == "failed" or failed_checks(details)
                   for details in checks.values() if isinstance(details, dict))

    checks = read_json(output / "validation_summary.json")["checks"]
    if not checks or failed_checks(checks):
        raise RuntimeError("See the implementation validation artifacts for failed or missing checks.")


def checkpoint_progress(record):
    import training_state as training

    if not record.get("checkpoint_dir"):
        return
    checkpoint = Path(record["checkpoint_dir"])
    last = checkpoint / "last.pt"
    record.update(last_checkpoint=last.is_file(), best_checkpoint=(checkpoint / "best.pt").is_file())
    if record["last_checkpoint"]:
        try:
            state = training.load_checkpoint(last)
            owner = read_json(checkpoint / "run.json")
            training.validate_checkpoint(state, owner["config"], record["manifest_sha256"])
            record["last_epoch"] = state["completed_epoch"]
            if "global_optimizer_step" in state:
                record["global_optimizer_step"] = state["global_optimizer_step"]
            if record["stage"] != "Overfit":
                record["best_val_f1"] = state["progress"]["best_metric"]
        except Exception as error:
            print(f"Checkpoint progress unavailable: {error}")


def run_action(previous, mode, retry_failed, *, has_last, has_owner):
    if previous == "Failed" and not retry_failed:
        return "hold"
    if mode == "new" and (has_last or has_owner):
        raise FileExistsError("Use resume='auto' or 'required', or choose a new run ID.")
    if has_last and not has_owner:
        raise FileNotFoundError("last.pt has no matching run owner.")
    if mode == "required" and not has_last:
        raise FileNotFoundError("resume='required' needs last.pt.")
    return "resume" if has_last else "start"


def run_identity(row):
    identity = {key: row[key] for key in IDENTITY}
    if MODELS[identity["model"]][3] is None:
        identity["pos_weight"] = float(row.get("pos_weight", 1000.0 if row["stage"] == "Full" else 1.0))
    if row.get("optimizer_update_limit") is not None:
        identity["optimizer_update_limit"] = row["optimizer_update_limit"]
    if identity["max_epochs"] is None:
        identity["max_epochs"] = STAGE_DEFAULT_EPOCHS[identity["stage"]]
    return identity


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def interrupt_record(record, error):
    completed = datetime.now(timezone.utc)
    elapsed = completed - datetime.fromisoformat(record["start_time"])
    record.update(status="Interrupted", completion_time=completed.isoformat(timespec="seconds"),
                  elapsed_s=round(elapsed.total_seconds(), 1), error=error)
    checkpoint_progress(record)


def execute_cells(cells, namespace, name, start, end):
    for index in range(start, end):
        source = "".join(cells[index]["source"])
        filename = f"{name}:code-cell-{index + 1}"
        print(f"Cell {index + 1}/{len(cells)}", flush=True)
        exec(compile(source, filename, "exec"), namespace)


def prepare_worker(row, paths, scratch):
    notebook = Path(paths["project_root"]) / "notebooks" / MODELS[row["model"]][0]
    prepared = scratch / "prepared.ipynb"
    boundary = RunAdapter().prepare(notebook, prepared, row) + 1
    return notebook.name, [cell for cell in read_json(prepared)["cells"] if cell["cell_type"] == "code"], boundary


def run_extension_preflight(row, paths, gpu, scratch):
    import pilot_data
    import torch
    import training_state as training

    if row != dnanet_extension_rows(retry_failed=row["retry_failed"])[int(row["pos_weight"] == 1000)]:
        raise ValueError("Preflight requires the fixed, unauthorized DNANet extension row.")
    name, cells, boundary = prepare_worker(row, paths, scratch)
    stops = [index for index, cell in enumerate(cells) if any(
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == "TRAINED_MODEL"
        for node in ast.walk(ast.parse("".join(cell["source"]))))]
    if len(stops) != 1 or stops[0] <= boundary:
        raise ValueError("Expected one DNANet training entry cell after validation.")
    namespace = {"__name__": "__main__", "RUNNER_EXTENSION_PREFLIGHT": True}
    execute_cells(cells, namespace, name, 0, boundary)
    config = namespace["TRAINING"]
    if config["authorize_training"] or config["resume"] != "required":
        raise ValueError("Preflight may only load checkpoints with training disabled.")
    if gpu:
        verify_gpu_idle(gpu, config)
    elif torch.cuda.is_available():
        raise RuntimeError("The CPU worker must not see CUDA.")
    namespace["OUT"] = scratch / "implementation"
    records = read_json(Path(paths["project_root"]) / EXTENSION_LINEAGE)
    lineage, = [arm for arm in records["arms"] if arm["run_id"] == row["run_id"]]
    runtime, loaded_cuda = None, None
    if gpu:
        execute_cells(cells, namespace, name, boundary, boundary + 1)
        training.validate_cuda(config["amp"])
        device = torch.device("cuda", torch.cuda.current_device())
        runtime = training.runtime_details(namespace["environment"], device, config["runtime"])
        runtime["driver"] = training.cuda_driver_version()
        loaded_cuda = training.verify_extension_runtime(lineage["required_runtime"], runtime)
        boundary += 1
    else:
        device = torch.device("cpu")
    execute_cells(cells, namespace, name, boundary, stops[0])
    validation = namespace["validation"]
    if any(validation[key]["status"] != "passed" for key in namespace["cpu_checks"]):
        raise ValueError("DNANet CPU implementation checks failed.")
    failed_cuda = {key: validation[key] for key in namespace["cuda_checks"] if validation[key]["status"] != "passed"}
    if gpu and failed_cuda:
        raise ValueError(f"DNANet CUDA/FP16 checks failed: {failed_cuda}")

    config, selection, train_indices, _ = namespace["dnanet_run_inputs"](config)
    output, checkpoint = namespace["TRAIN_OUTPUT"], namespace["CHECKPOINT_DIR"]
    checksum = training.manifest_digest(paths["manifest"])
    _, lineage = verify_extension_owner(paths, row, output, checkpoint, config, checksum)

    last = training.load_checkpoint(checkpoint / "last.pt")
    training.validate_checkpoint(last, config, checksum)
    steps = training.verify_extension_progress(last)
    epoch = last["completed_epoch"]
    if epoch == 4:
        for filename, digest in lineage["staged_checkpoint_sha256"].items():
            if pilot_data.digest(checkpoint / filename) != digest:
                raise ValueError(f"Staged checkpoint SHA-256 differs: {filename}")
        if (last["optimizer"]["param_groups"][0]["lr"] != lineage["parent_next_lr"]
                or last["scaler"]["scale"] != lineage["parent_amp_scale"]):
            raise ValueError("Staged optimizer LR or AMP scaler differs from lineage.")
    history = last["history"]
    orders = [item["train_order_sha256"] for item in history]
    if (orders[:4] != lineage["parent_order_and_flip_hashes"]
            or last["sampling"]["initial_model_sha256"] != lineage["initial_model_sha256"]):
        raise ValueError("Parent order, flips or initialization differs from lineage.")
    if epoch > 4:
        saved_selection = {key: value for key, value in last["sampling"].items() if key != "completed_epoch"}
        verify_extension_exports(output, checkpoint, config, checksum, history, sampling=saved_selection,
                                 recover_latest=True)

    best_epoch = last["progress"]["best_epoch"]
    for filename in ("best.pt", "best.pending.pt", "last.pt"):
        candidate = checkpoint / filename
        try:
            best = training.load_checkpoint(candidate)
            training.validate_checkpoint(best, config, checksum)
        except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
            continue
        if (best["completed_epoch"] == best_epoch and
                best["progress"]["best_metric"] == last["progress"]["best_metric"]):
            break
    else:
        raise ValueError(f"Missing committed best checkpoint for epoch {best_epoch}.")
    del best

    if gpu:
        runtime = training.runtime_details(namespace["environment"], device, config["runtime"])
        runtime["driver"] = training.cuda_driver_version()
    training.seed_randomness(config["seed"], cuda=bool(gpu))
    model = namespace["DNANet"](**config["architecture"]).to(device)
    initialization = training.initial_model_digest(model)
    selection["initial_model_sha256"] = initialization if gpu else lineage["initial_model_sha256"]
    optimizer, scheduler, scaler = namespace["create_optimizer"](model, config, device.type)
    resume = namespace["restore_dnanet_state"](last, model, optimizer, scheduler, scaler,
                                                config, selection, runtime, device)
    if (optimizer.param_groups[0]["lr"] != last["optimizer"]["param_groups"][0]["lr"]
            or scheduler.state_dict() != last["scheduler"] or scaler.state_dict() != last["scaler"]):
        raise ValueError("Optimizer, scheduler or AMP scaler did not restore exactly.")
    restored = optimizer.state_dict()["state"]
    if restored.keys() != last["optimizer"]["state"].keys():
        raise ValueError("Restored AdamW parameter IDs differ.")
    for key, state in restored.items():
        for field, tensor in last["optimizer"]["state"][key].items():
            torch.testing.assert_close(state[field].cpu(), tensor, atol=0, rtol=0)

    if not gpu:
        image = torch.zeros((1, 1, 32, 64))
        target = torch.zeros_like(image)
        target[0, 0, 12, 20] = 1
        batch = {"image": image, "target": target, "valid_mask": torch.ones_like(image, dtype=torch.bool),
                 "metadata": [{"original_shape": (32, 64), "flipped": False}]}
        cpu_config = config | {"amp": False, "pin_memory": False}
        _, scores, _, points = namespace["validate_epoch"](model, [batch], device, cpu_config)
        _, original_scores, _, _ = namespace["validate_epoch"](
            model, [batch], device, cpu_config | {"run_id": lineage["parent_run_id"]},
        )
        if scores != original_scores:
            raise ValueError("Expanded grid changed the original Pilot scores in the CPU probe.")
        namespace["publish_extension_metrics"](scratch, 5, points)

    order_hashes = {}
    loader_config = config if gpu else config | {"pin_memory": False}
    for probe_epoch in sorted({4, epoch, min(epoch + 1, 8)}):
        loader = namespace["epoch_loader"]("Train", train_indices, probe_epoch, loader_config, optimize=True)
        digest = hashlib.sha256()
        ids = []
        for batch in loader:
            for frame in batch["metadata"]:
                ids.append(frame["image_id"])
                digest.update(f'{frame["image_id"]}:{int(frame["flipped"])}\n'.encode("ascii"))
        if len(ids) != 512 or set(ids) != set(selection["train_ids"]):
            raise ValueError("Training loader differs from the frozen 512 Train IDs.")
        order_hashes[str(probe_epoch)] = digest.hexdigest()
        if probe_epoch <= epoch and order_hashes[str(probe_epoch)] != orders[probe_epoch - 1]:
            raise ValueError(f"Loader order or flips differ from the committed epoch {probe_epoch}.")
    summary = {"run_id": row["run_id"], "device": str(device), "completed_epoch": epoch, "optimizer_step": steps,
               "next_epoch": epoch + 1 if epoch < 8 else None, "best_epoch": best_epoch,
               "resume": "required", "cuda_rng": resume["cuda_rng"], "loaded_cuda_runtime": loaded_cuda,
               "runtime": runtime, "train_order_and_flip_sha256": orders,
               "loader_order_and_flip_sha256": order_hashes,
               "initial_model_sha256_matches": initialization == lineage["initial_model_sha256"],
               "split_membership": validation["split_membership"]["counts"],
               "updates_executed": namespace["scope_counters"]["optimizer_steps"]}
    print("PREFLIGHT PASS " + json.dumps(summary), flush=True)
    return summary


def worker_environment(paths, environment, gpu):
    return {**os.environ, "IRSTD_ENVIRONMENT": environment.lower(),
            **{f"IRSTD_{key.upper()}": value for key, value in paths.items()},
            "CUDA_VISIBLE_DEVICES": gpu["uuid"] if gpu else "-1", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}


def extension_preflight_worker(row, paths, runtime, gpu=None, *, log=None):
    with TemporaryDirectory(prefix="irstd-extension-preflight-") as temporary:
        work = Path(temporary)
        request = work / "request.json"
        request.write_text(json.dumps([row, paths, runtime, gpu]), encoding="utf-8")
        env = worker_environment(paths, "Colab", gpu)
        env["MPLCONFIGDIR"] = str(work / "matplotlib")
        log = log if log is not None else work / "preflight.log"
        command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(request), "--extension-preflight"]
        print(f"PREFLIGHT START {row['run_id']} · {gpu['name'] if gpu else 'CPU'}", flush=True)
        with log.open("x", encoding="utf-8") as stream, subprocess.Popen(
            command, cwd=paths["project_root"], env=env, stdout=stream, stderr=subprocess.STDOUT,
        ) as child:
            try:
                returncode = wait_for_worker(child, log, f"PREFLIGHT {row['run_id']}")
            finally:
                if child.poll() is None:
                    child.terminate()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        summary = read_json(work / "response.json")
        print(f"PREFLIGHT PASS {row['run_id']} · {summary['device']} · epoch {summary['completed_epoch']}"
          f" · optimizer step {summary['optimizer_step']} · next epoch {summary['next_epoch']} / 8"
          f" · CUDA RNG {summary['cuda_rng']}", flush=True)
        return summary


def run_one(row, paths, runtime, gpu, scratch, process_resources):
    import training_state as training

    directory = state_directory(paths, row)
    status_path = directory / "status.json"
    # The checkpoint-side guard works even if two queues specify different output roots.
    locks = Path(paths["checkpoint_root"]) / ".experiment_runner"
    with training.run_lock(locks / row["run_id"].lower()), training.run_lock(directory):
        previous = status_view(paths, row)
        identity = run_identity(row)
        if run_identity(previous.get("identity", identity)) != identity:
            raise ValueError("This run ID belongs to a different queue configuration.")
        if previous["status"] == "Running":
            interrupt_record(previous, "Previous worker ended without writing a final status.")
            training.write_json(status_path, previous)

        log_path = directory / f"{scratch.name}.log"
        record = {key: row[key] for key in ("model", "experiment", "run_id", "environment", "stage")}
        record.update(status="Running", identity=identity, runtime={**runtime, "selected_gpu": gpu},
                      pid=os.getpid(), attempt=scratch.name, start_time=now(), log=str(log_path))
        started = time.monotonic()
        output = checkpoint = config = checksum = None
        durable_complete = previous["status"] == "Completed"
        with log_path.open("x", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                if not durable_complete and (previous["status"] != "Failed" or row["retry_failed"]):
                    training.write_json(status_path, record)
                print(json.dumps(record, indent=2), flush=True)
                if row["stage"] == "Full":
                    from e01_full_training import run_worker

                    if previous["status"] == "Failed" and not row["retry_failed"]:
                        return {**previous, "status": "Skipped", "action": "Set retry_failed=True"}
                    name, slug, _, _ = MODELS[row["model"]]
                    temp_root = Path(gettempdir())
                    process_resources.enter_context(training.run_lock(
                        temp_root / "irstd-experiment-runner" / gpu["uuid"].lower()))
                    verify_gpu_idle(gpu, {"stage": "Full"})
                    full = run_worker(row, paths, runtime, Path(paths["project_root"]) / "notebooks" / name,
                                      slug, scratch.name)
                    record.update(full, completion_time=now(), elapsed_s=round(time.monotonic() - started, 1))
                    training.write_json(status_path, record)
                    return record
                name, cells, boundary = prepare_worker(row, paths, scratch)
                namespace = {"__name__": "__main__"}
                execute_cells(cells, namespace, name, 0, boundary)
                config = namespace["TRAINING"]
                output, checkpoint = namespace["TRAIN_OUTPUT"], namespace["CHECKPOINT_DIR"]
                checksum = training.manifest_digest(paths["manifest"])
                print(f"RUN CONFIG {row['run_id']} · {config['model_variant']} · {config['stage']}"
                      f" · BCE pos_weight {config.get('pos_weight', 'n/a')} · seed {config['seed']}"
                      f" · batch {config['physical_batch_size']} × {config['accumulation_steps']}"
                      f" · target epoch {config['max_epochs']}", flush=True)
                record.update(manifest_sha256=checksum, checkpoint_dir=str(checkpoint) if checkpoint else None)
                if durable_complete and previous["manifest_sha256"] != checksum:
                    raise ValueError("The manifest differs from the completed run.")
                if checkpoint is not None:
                    marker = training.completion_path(checkpoint / "complete.json", config)
                    pending = marker.with_name(f".runner-{marker.stem}.pending.json")
                    with training.run_lock(checkpoint), training.run_lock(output):
                        has_owner = (checkpoint / "run.json").is_file()
                        extension = config["run_id"] in training.DNANET_EXTENSION_IDS.values()
                        if extension:
                            _, extension_arm = verify_extension_owner(paths, row, output, checkpoint, config, checksum)
                        elif has_owner:
                            owner_matches(output, checkpoint, config, checksum)
                        if marker.exists():
                            print("ARTIFACTS VERIFY · existing completion", flush=True)
                            record.update(artifacts(output, checkpoint, config, checksum, marker,
                                                    previous_files=previous.get("checkpoint_files")))
                            record.update(status="Completed", completion_time=now())
                            if not durable_complete:
                                if previous["status"] == "Interrupted":
                                    for key in ("start_time", "elapsed_s", "pid", "attempt", "log", "runtime"):
                                        if key in previous:
                                            record[key] = previous[key]
                                training.write_json(status_path, record)
                            return {**(previous if durable_complete else record), "status": "Skipped",
                                    "action": "Complete"}
                        if extension:
                            state = training.load_checkpoint(checkpoint / "last.pt")
                            if state["completed_epoch"] >= training.DNANET_EXTENSION_EPOCHS:
                                raise RuntimeError("DNANet reached epoch 8. Use finalization-only recovery.")
                    if durable_complete:
                        raise FileNotFoundError(marker)
                    namespace["RUNNER_PENDING_COMPLETE"] = pending
                elif durable_complete:
                    implementation_artifacts(namespace["OUT"])
                    return {**previous, "status": "Skipped", "action": "Complete"}
                action = run_action(previous["status"], row["resume"], row["retry_failed"],
                                    has_last=bool(checkpoint and (checkpoint / "last.pt").is_file()),
                                    has_owner=bool(checkpoint and has_owner))
                if action == "hold":
                    return {**previous, "status": "Skipped", "action": "Set retry_failed=True"}
                record["action"] = action
                training.write_json(status_path, record)
                if gpu:
                    temp_root = Path("/tmp") if runtime["environment"] == "Colab" else Path(gettempdir())
                    process_resources.enter_context(training.run_lock(
                        temp_root / "irstd-experiment-runner" / gpu["uuid"].lower()))
                    verify_gpu_idle(gpu, config)
                if checkpoint is not None:
                    training.validate_cuda(config["amp"])
                    pending.unlink(missing_ok=True)
                execute_cells(cells, namespace, name, boundary, len(cells))
                if checkpoint is not None:
                    with training.run_lock(checkpoint), training.run_lock(output):
                        if marker.exists():
                            raise FileExistsError(marker)
                        print("ARTIFACTS VERIFY · checkpoints, history and Validation reports", flush=True)
                        if extension and read_json(pending)["best_epoch"] < extension_arm["first_new_epoch"]:
                            expected = extension_arm["staged_checkpoint_sha256"]["best.pt"]
                            if training.manifest_digest(checkpoint / "best.pt") != expected:
                                raise ValueError("Inherited best.pt SHA-256 differs from the verified parent transfer.")
                        record.update(artifacts(output, checkpoint, config, checksum, pending))
                        os.replace(pending, marker)
                        print("ARTIFACTS PASS · completion marker committed", flush=True)
                else:
                    implementation_artifacts(namespace["OUT"])
                record["status"] = "Completed"
            except (Exception, KeyboardInterrupt, SystemExit) as error:
                traceback.print_exc()
                record.update(status="Interrupted" if isinstance(error, KeyboardInterrupt) else "Failed",
                              error=f"{type(error).__name__}: {error}"[:400])
                checkpoint_progress(record)
            record.update(completion_time=now(), elapsed_s=round(time.monotonic() - started, 1))
            if not durable_complete or row["stage"] == "Full":
                training.write_json(status_path, record)
            return record


def wait_for_worker(child, log_path, label, *, bootstrap_path=None):
    started = last_update = time.monotonic()
    streams = {path: [None, "", False] for path in (log_path, bootstrap_path) if path is not None}
    epoch, phase, progress = 1, None, None
    trace = False
    with ExitStack() as resources:
        while True:
            try:
                returncode = child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                returncode = None
            current = time.monotonic()
            prefix = f"{label} · {current - started:.0f}s"
            for path, stream in streams.items():
                log, partial, unavailable = stream
                if unavailable:
                    continue
                try:
                    if log is None and path.is_file():
                        log = resources.enter_context(path.open(encoding="utf-8", errors="replace"))
                    if log is None:
                        continue
                    chunk = log.read()
                except OSError as error:
                    print(f"{prefix} · live log unavailable: {error}", flush=True)
                    stream[2] = True
                    continue
                lines = (partial + chunk).split("\n")
                stream[:2] = [log, lines.pop() if returncode is None else ""]
                for line in lines:
                    if not line:
                        continue
                    if line.startswith("Traceback (most recent call last):"):
                        trace = True
                    if trace or (returncode and path == bootstrap_path):
                        print(line, flush=True)
                        continue
                    completed = re.match(r"Epoch (\d+)/\d+ \| Train loss ", line)
                    if completed:
                        print(f"{prefix} · {line} | last.pt saved", flush=True)
                        epoch, phase, progress = int(completed[1]) + 1, None, None
                        last_update = current
                    elif line.startswith(("Restored best checkpoint", "Diagnostic:", "ARTIFACTS ", "RUN CONFIG ")):
                        print(f"{prefix} · {line}", flush=True)
                        last_update = current
                    elif line.startswith("FULL "):
                        event = json.loads(line[5:])
                        kind = event["event"]
                        fields = ("epoch", "phase", "samples", "total", "optimizer_step", "eta_s", "loss",
                                  "train_loss", "val_loss", "val_object_f1", "val_threshold", "val_pd", "val_fppi",
                                  "feasible", "lr", "next_learning_rate", "global_optimizer_step", "status",
                                  "generation", "total_s", "reason", "rollback", "attempts", "overflows",
                                  "val_pixel_f1", "without_improvement")
                        summary = " · ".join(f"{key}={event[key]}" for key in fields if event.get(key) is not None)
                        if kind != "checkpoint_rotation":
                            print(f"{prefix} · {kind} {summary}".rstrip(), flush=True)
                            last_update = current
                    elif line.startswith(("Train:", "Validation:")):
                        new_phase = line.split(":", 1)[0].lower()
                        percent = re.search(r"\d+%", line)
                        counts = re.search(r"\b\d+/\d+\b", line)
                        eta = re.search(r"<([\d:]+)", line)
                        if percent and counts:
                            progress = f"{percent[0]} ({counts[0]})" + (f" · ETA {eta[1]}" if eta else "")
                            if new_phase != phase:
                                print(f"{prefix} · epoch {epoch} · {new_phase} {progress}", flush=True)
                                last_update = current
                            phase = new_phase
                    elif " · " in line:
                        resumed = re.search(r"'completed_epoch': (\d+)", line)
                        if resumed and int(resumed[1]):
                            epoch = int(resumed[1]) + 1
                            print(f"{prefix} · {line}", flush=True)
                            last_update = current
            if returncode is not None:
                return returncode
            if current - last_update >= 30:
                message = f"epoch {epoch} · {phase} {progress}" if progress else "worker active"
                print(f"{prefix} · {message}", flush=True)
                last_update = current


def launch(row, paths, runtime, gpu):
    check_authorization(row)
    if row["stage"] == "Full":
        if row["environment"] == "Colab":
            raise RuntimeError("Full Colab needs the validated durable backend and ownership integration.")
        cache = paths.get("full_dataset_root") or os.getenv("IRSTD_FULL_DATASET_ROOT")
        if not cache:
            raise PermissionError("Set IRSTD_FULL_DATASET_ROOT to the isolated, allowlisted cache.")
        # The legacy verifier checks dataset_root metadata. For Full it must point at the scoped cache.
        paths = {**paths, "full_dataset_root": str(Path(cache).resolve()), "dataset_root": str(Path(cache).resolve())}
    if row["stage"] != "Implementation" and gpu is None:
        raise RuntimeError("Training needs a visible NVIDIA GPU.")
    if runtime["environment"] != row["environment"] or current_environment() != row["environment"]:
        raise ValueError("The worker must execute in its assigned environment.")
    env = worker_environment(paths, runtime["environment"], gpu)
    scratch_root = "/tmp" if runtime["environment"] == "Colab" else None
    with TemporaryDirectory(prefix=f"irstd-{uuid.uuid4().hex[:12]}-", dir=scratch_root) as temp:
        work = Path(temp)
        env["MPLCONFIGDIR"] = str(work / "matplotlib")
        request = work / "request.json"
        request.write_text(json.dumps([row, paths, runtime, gpu]), encoding="utf-8")
        label = f"{row['model']} / {row['run_id']}"
        log_path = state_directory(paths, row) / f"{work.name}.log"
        bootstrap_path = work / "bootstrap.log"
        isolation = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                     else {"start_new_session": True})
        with bootstrap_path.open("w", encoding="utf-8") as bootstrap:
            with subprocess.Popen([sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(request)],
                                  cwd=paths["project_root"], env=env, stdout=bootstrap,
                                  stderr=subprocess.STDOUT, **isolation) as child:
                print(f"{label} · worker PID {child.pid} · {log_path}", flush=True)
                try:
                    returncode = wait_for_worker(child, log_path, label, bootstrap_path=bootstrap_path)
                except BaseException:
                    # The next lock holder recognizes the unfinished record even after a hard kill.
                    if child.poll() is None:
                        child.terminate()
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                    record_worker_exit(row, paths, work.name)
                    raise
        if bootstrap_path.stat().st_size:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("ab") as log, bootstrap_path.open("rb") as bootstrap:
                log.write(bootstrap.read())
        response = work / "response.json"
        if response.is_file():
            result = read_json(response)
            if not returncode:
                return result
            if result["status"] in {"Failed", "Interrupted"}:
                return result | {"worker_exit_code": returncode}
        if returncode or not response.is_file():
            interrupted = record_worker_exit(row, paths, work.name)
            if interrupted:
                return interrupted | {"worker_exit_code": returncode}
        bootstrap_lines = bootstrap_path.read_text(encoding="utf-8", errors="replace").splitlines()
        detail = bootstrap_lines[-1] if bootstrap_lines else f"Inspect {log_path}."
        raise RuntimeError(f"Worker exited with code {returncode}. {detail}")


def record_worker_exit(row, paths, attempt):
    directory = state_directory(paths, row)
    if not (directory / "status.json").is_file():
        return None
    import training_state as training

    try:
        with training.run_lock(directory):
            record = status_view(paths, row)
            if record.get("attempt") == attempt and record["status"] == "Running":
                interrupt_record(record, "Worker exited before recording a final status. Check its attempt log.")
                training.write_json(directory / "status.json", record)
                return record
    except RuntimeError:
        # A replacement worker already owns the status lock.
        return None
    return None


def execute_queue(queue, paths, runtime, gpu, *, dry_run=True, stop_on_error=True):
    results = []
    for row in queue:
        if dry_run:
            results.append(status_view(paths, row))
            continue
        try:
            result = launch(row, paths, runtime, gpu)
        except KeyboardInterrupt:
            result = {**status_view(paths, row), "status": "Interrupted", "error": "Runner interrupted."}
        except Exception as error:
            result = {**status_view(paths, row), "status": "Failed",
                      "error": f"{type(error).__name__}: {error}"[:400]}
        print(f"{row['run_id']} · {result['status']} · {result.get('error') or result.get('action', '')}",
              flush=True)
        results.append(result)
        if result["status"] == "Interrupted" or (stop_on_error and result["status"] == "Failed"):
            break
    return results


if __name__ == "__main__":
    request = Path(sys.argv[1]).resolve()
    row, paths, runtime, gpu = read_json(request)
    if sys.argv[2:] == ["--extension-preflight"]:
        environment = current_environment()
        if gpu and environment != "Colab":
            raise RuntimeError("The CUDA extension preflight requires Colab.")
        verify_paths(paths, environment)
        result = run_extension_preflight(row, paths, gpu, request.parent)
        (request.parent / "response.json").write_text(json.dumps(result), encoding="utf-8")
        sys.exit(0)
    if len(sys.argv) != 2:
        raise ValueError("Unexpected worker arguments.")
    check_authorization(row)
    if current_environment() != row["environment"] or runtime["environment"] != row["environment"]:
        raise ValueError("The worker runtime does not match the queue assignment.")
    if row["stage"] != "Implementation" and gpu is None:
        raise RuntimeError("Training needs a visible NVIDIA GPU.")
    verify_paths(paths, row["environment"])
    with ExitStack() as process_resources:
        result = run_one(row, paths, runtime, gpu, request.parent, process_resources)
        (request.parent / "response.json").write_text(json.dumps(result), encoding="utf-8")
    sys.exit({"Failed": 1, "Interrupted": 130}.get(result["status"], 0))
