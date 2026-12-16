"""Run the frozen E02 and E06 configurations using the existing Full journals."""

import argparse
import json
import os
import re
import socket
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import e01_colab_data as cache_data
import e01_full_protocol as protocol
import training_state as training
from e01_colab_manual import MountedCheckpoints, attempt_paths, check_mount, read_record
from e01_colab_launch import AttemptLog
from e01_full_checkpoints import Checkpoints
from e01_full_training import (FullRun, PauseAtBoundary, json_logger, notebook_kernels,
                               runtime_fingerprint, segmentation_data)


PROJECT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("supplementary_config.json")
CONFIGURATIONS = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SAMPLE_CELLS = ("e02-1", "e02-3", "e02-5", "e02-7", "e02-10", "e02-11", "e02-13",
                "e02-14", "e02-16", "e02-17", "e02-full-1", "e02-full-2")
CODE = ("supplementary_training.py", "e01_full_training.py", "e01_full_checkpoints.py", "e01_colab_launch.py",
        "e01_full_protocol.py", "e01_full_policy.json", "e01_colab_manual.py", "e01_colab_data.py",
        "training_state.py", "pilot_data.py", "model_reporting.py")


def configure_device(expected):
    training.validate_cuda(True)
    device = torch.device("cuda", torch.cuda.current_device())
    actual = torch.cuda.get_device_name(device)
    if not re.search(rf"\b{re.escape(expected)}\b", actual):
        raise RuntimeError(f"Expected {expected}, found {actual}")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return device


def frozen_config(variant):
    config = CONFIGURATIONS[variant]
    sizes = (config["physical_batch_size"], config["accumulation_steps"])
    if sizes[0] * sizes[1] != 4 or config["validation_amp"] or config["validation_batch_size"] != 1:
        raise ValueError("Supplementary training must retain effective batch four and FP32 validation.")
    return config | {"seed": 2026, "initial_epochs": 1, "max_epochs": 50, "workers": 0,
                     "pin_memory": True,
                     "optimizer": protocol.POLICY["optimizer"] | {"weight_decay": config["weight_decay"]},
                     "scheduler": protocol.POLICY["scheduler"], "stopping": protocol.STOPPING,
                     "preprocessing": protocol.POLICY["preprocessing"]}


def load_yolo(cache, device, *, benchmark=False):
    notebook = PROJECT / "notebooks/30_E02_YOLO_Baseline.ipynb"
    cells = {cell["id"]: "".join(cell["source"]) for cell in
             json.loads(notebook.read_text(encoding="utf-8-sig"))["cells"] if cell["cell_type"] == "code"}
    ns = {"__name__": __name__, "PauseAtBoundary": PauseAtBoundary, "SUPPLEMENTARY_PROJECT": PROJECT}
    for cell in SAMPLE_CELLS:
        source = cells[cell]
        if cell == "e02-1":
            source = source.replace('Path(os.getenv("IRSTD_PROJECT_ROOT") or Path.cwd()).resolve()',
                                    "SUPPLEMENTARY_PROJECT")
        if cell == "e02-3":
            source = source[:source.index('if MODE not in')]
            source = "\n".join(line for line in source.splitlines()
                               if not line.startswith(("MODE = ", "RUN_ID = ", "DATASET_ROOT = ")))
        exec(compile(source, f"{notebook.name}:{cell}", "exec"), ns)
        if cell == "e02-3":
            ns.update(MODE="benchmark" if benchmark else "full", DATASET_ROOT=Path(cache).resolve(),
                      device=device)
    return ns, {notebook.name: protocol.fingerprint({name: cells[name] for name in SAMPLE_CELLS})}


def initialization(variant, source_dir, emit):
    if variant == "yolo-scratch":
        return {"method": "native_scratch"}, None, None
    if variant == "yolo-coco":
        from e02_yolo_transfer import initialize_coco, transfer_identity
        lineage = transfer_identity()
        apply = initialize_coco
        module = "e02_yolo_transfer.py"
    else:
        from segformer_transfer import initialize_mit_b0, MIT_B0_PROVENANCE
        lineage = {"source_sha256": MIT_B0_PROVENANCE["sha256"],
                   "mapping_sha256": CONFIGURATIONS[variant]["mapping_sha256"],
                   "input_adaptation": "rgb_kernel_channel_sum_keep_bias"}
        apply = initialize_mit_b0
        module = "segformer_transfer.py"
    filename = CONFIGURATIONS[variant]["weight"]

    def apply_fresh(model):
        audit = apply(model, Path(source_dir) / filename)
        observed = audit.get("identity", {key: audit.get(key) for key in lineage})
        if observed != lineage:
            raise ValueError("Verified weight mapping differs from the frozen initialization identity.")
        emit("pretrained_tensors_verified", initialization=lineage)

    return lineage, apply_fresh, module


def numerical_identity(device, environment, kernels):
    return runtime_fingerprint({"environment": environment}, device) | {
        "numpy": np.__version__, "opencv": kernels["cv2"].__version__,
        "pillow": kernels["Image"].__version__, "torch_config": torch.__config__.show(),
    }


def prepare_segformer(config, device, cache, roles, initialize=None):
    path = PROJECT / "notebooks/07_SegFormer.ipynb"
    kernels, model_name, sample_name, code = notebook_kernels(path, "segformer")
    config.update(architecture=kernels["MODEL_CONFIG"], encoder_stages=kernels["STAGES"],
                  mlp_ratio=kernels["MLP_RATIO"], loss=protocol.POLICY["loss"],
                  pos_weight=protocol.POLICY["loss"]["pos_weight"], selection=protocol.SELECTION)
    data = segmentation_data(cache, roles, kernels, sample_name, verify_layout=False)
    training.seed_randomness(config["seed"], cuda=device.type == "cuda")
    model = kernels[model_name](**config["architecture"]).to(device)
    if sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != 3_711_265:
        raise ValueError("Unexpected native SegFormer parameter count.")
    if initialize is not None:
        initialize(model)
    return (model, *kernels["create_optimizer"](model, config)), kernels, data, code


def scientific_execution(settings, config):
    mode, run_id, cap = settings["mode"], settings["run_id"], settings["epoch_limit"]
    if mode not in {"fresh", "resume"} or not re.fullmatch(
            rf"{config['run_prefix']}[A-Za-z0-9_-]+", run_id):
        raise ValueError("Select a path-safe run ID belonging to this initialization variant.")
    if (type(cap) is not int or not 1 <= cap <= config["max_epochs"]
            or settings["authorization"] != f"{run_id}:{cap}"):
        raise PermissionError("Provide explicit run-specific authorization as RUN_ID:EPOCH_LIMIT.")
    if mode == "fresh" and cap != 1:
        raise PermissionError("The first authorization covers exactly one completed epoch.")
    reviewed = settings.get("reviewed_epochs", [])
    if (not isinstance(reviewed, list) or any(type(epoch) is not int or epoch not in {1, 12} for epoch in reviewed)
            or (mode == "fresh" and reviewed) or (cap > 1 and 1 not in reviewed)):
        raise PermissionError("An extension requires the actual first-epoch review.")
    if not str(settings.get("runtime_review", "")).strip():
        raise PermissionError("Record the runtime benchmark and precision review before scientific execution.")
    return {"mode": "initial" if mode == "fresh" else "continue", "approval": settings["authorization"],
            "pause_after_epoch": cap, "initial_reviewed": [1] if 1 in reviewed else [],
            "no_feasible_reviewed": [12] if 12 in reviewed else []}


def fit_yolo(ns, stack, store, execution, run_id, output, pause_request, emit, *, new):
    config = stack[0]
    rows = ns["train_rows"]
    ns.update(RUN_ID=run_id, OUTPUT=output)
    recovered = {}
    saved = store.open(new=new, verify_state=lambda row: recovered.update(ns["restore_state"](row, stack, len(rows))))
    if saved is None:
        state = ns["scratch_state"](len(rows))
        ns["commit"](store, state, stack)
    else:
        state = recovered
    del saved
    if any(epoch > state["completed_epoch"] for epoch in
           execution["initial_reviewed"] + execution["no_feasible_reviewed"]):
        raise PermissionError("A review must refer to a committed epoch.")
    last_commit = time.monotonic()
    while True:
        status, reason = protocol.boundary_status(config, execution, state["completed_epoch"], state["progress"])
        if status != "Running":
            return ns["export_full"](state, store, reason) | {"status": status}
        if reason := pause_request():
            return ns["export_full"](state, store, reason) | {"status": "Paused"}
        if state["phase"] == "epoch_complete":
            ns["begin_epoch"](state, len(rows))
        while state["phase"] == "train":
            store.check_owner()
            stop = min(len(rows), state["cursor"]["samples"] + ns["CHUNK_FRAMES"])
            _, updated, skipped = ns["train_chunk"](stack, rows, state, stop)
            emit("train_progress", epoch=state["epoch"], samples=stop, updates=updated, skipped=skipped,
                 scaler=stack[4].get_scale())
            reason = pause_request()
            if state["phase"] == "post_train" or reason or time.monotonic() - last_commit >= 900:
                ns["commit"](store, state, stack)
                last_commit = time.monotonic()
            if reason:
                return ns["export_full"](state, store, reason) | {"status": "Paused"}
        try:
            row = ns["finish_epoch"](state, stack, store, pause_request=pause_request)
        except PauseAtBoundary as pause:
            return ns["export_full"](state, store, str(pause)) | {"status": "Paused"}
        last_commit = time.monotonic()
        ns["export_full"](state, store, "epoch_committed")
        emit("epoch_committed", epoch=row["epoch"], val_object_f1=row["val_object_f1"],
             attempts=row["optimizer_attempts"], skipped=row["amp_overflows"])


def run_scientific(settings, cache, weights, *, device, durable, work, deadline=None, package_sha256=None):
    variant, run_id = settings["variant"], settings["run_id"]
    config = frozen_config(variant)
    execution = scientific_execution(settings, config)
    new = settings["mode"] == "fresh"
    environment = settings["environment"]
    attempt = uuid.uuid4().hex
    emit = json_logger(run_id, attempt)
    roles, manifests = cache_data.frozen_roles(PROJECT)
    lineage, initializer, transfer_module = initialization(variant, weights, emit)
    config["initialization"] = lineage
    code = {name: training.manifest_digest(PROJECT / "notebooks" / name)
            for name in (*CODE, *([transfer_module] if transfer_module else []))}
    code[CONFIG_PATH.name] = training.manifest_digest(CONFIG_PATH)
    colab = environment == "Colab"
    cache = protocol.verify_cache(cache, roles) if colab else Path(cache).resolve(strict=True)
    if variant.startswith("yolo"):
        ns, hashes = load_yolo(cache, device)
        ns["CONFIG"].update(config | {"optimizer": ns["CONFIG"]["optimizer"]})
        yolo = ns["make_stack"](config["physical_batch_size"], initialize=initializer if new else None)
        config = yolo[0]
        kernels = ns
        for name in ("02_Preprocessing.ipynb", "05_UNet.ipynb", "08_YOLO.ipynb"):
            source = PROJECT / "notebooks" / name
            hashes[name] = protocol.fingerprint(["".join(cell["source"]) for cell in
                json.loads(source.read_text(encoding="utf-8-sig"))["cells"] if cell["cell_type"] == "code"])
        config["native_yaml_sha256"] = ns["YAML_SHA256"]
        config["native_dependencies"] = ns["VERSIONS"]
    else:
        stack, kernels, data, hashes = prepare_segformer(config, device, cache, roles, initializer if new else None)
    identity = {"run_id": run_id, "config": config, "code": code | hashes, "package_sha256": package_sha256,
                "manifest": manifests, "archive_sha256": cache_data.ARCHIVE_SHA256,
                "known_mask_hashes": protocol.fingerprint(cache_data.mask_hashes(PROJECT, roles)),
                "runtime": numerical_identity(device, environment, kernels), "train_size": len(roles["full_train"])}
    durable, work = Path(durable), Path(work)
    run = durable / config["experiment"] / "runs" / run_id
    run.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        if colab:
            check_mount(durable)
            base = {"run_id": run_id, "attempt": attempt, "runtime": socket.gethostname()}
            local, mounted = locks.enter_context(attempt_paths(
                work, run, base, new=new, confirmation=settings.get("replacement"),
                approval=execution["approval"], budget=settings["budget"]))
            output = mounted / "reports"
            checkpoint_dir = local / "checkpoints"
            checkpoint_dir.mkdir()
            store = MountedCheckpoints(checkpoint_dir, run / "manual/generations", identity, emit)

            def check_owner():
                record = read_record(run / "manual/last_attempt.json")
                if record["attempt"] != attempt or record["runtime"] != base["runtime"]:
                    raise PermissionError("This Colab attempt lost run ownership.")

            store.check_owner = check_owner
        else:
            if new:
                run.mkdir(exist_ok=False)
            elif not run.is_dir():
                raise FileNotFoundError(f"No existing supplementary run: {run}")
            output = run / "reports"
            checkpoint_dir = run / "checkpoints"
            locks.enter_context(training.run_lock(checkpoint_dir))
            store = Checkpoints(checkpoint_dir, identity, emit)

        output.mkdir(exist_ok=True)
        if colab:
            log = locks.enter_context(AttemptLog(local / "events.jsonl", mounted / "events.jsonl", base))
            emit = store.emit = log.emit
        training.write_json(output / f"authorization-{attempt}.json", {
            **execution, "runtime_review": settings["runtime_review"], "budget": settings.get("budget")})

        def pause_request():
            store.check_owner()
            if (run / "pause.request").is_file():
                return "operator_pause"
            if deadline is not None and time.monotonic() >= deadline:
                return "session_time_limit"
            return None

        try:
            if variant.startswith("yolo"):
                result = fit_yolo(ns, yolo, store, execution, run_id, output, pause_request, emit, new=new)
            else:
                trainer = FullRun(*stack, device, config, kernels, data, store, output, emit, pause_request=pause_request)
                result = trainer.fit(execution, new=new)
        except Exception as error:
            store.check_owner()
            if store.source is not None:
                store.load(store.source)
            training.write_json(output / "supplementary_status.json", {
                "status": "Failed", "reason": str(error), "latest_verified_checkpoint": store.source})
            raise
        if store.source is not None:
            store.load(store.source)
        training.write_json(output / "supplementary_status.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("settings", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=PROJECT / "data")
    parser.add_argument("--durable", type=Path, default=PROJECT / "checkpoints/supplementary")
    args = parser.parse_args()
    local_settings = json.loads(args.settings.read_text(encoding="utf-8")) | {"environment": "Local"}
    scientific_execution(local_settings, frozen_config(local_settings["variant"]))
    print(run_scientific(local_settings, args.cache, args.weights, device=configure_device("RTX 3050"),
                         durable=args.durable, work=args.durable))
