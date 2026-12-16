"""Build and launch the development-only DNANet E01 continuation package."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

import run_experiments as runner


PROJECT = Path(__file__).resolve().parents[1]
LINEAGE = runner.EXTENSION_LINEAGE
PACKAGE_NAME = "irstd-dnanet-e01-e08-recovery-v2.zip"
SCOPE = Path("dnanet/pilot/E01")
DRIVE_ROOT = Path("/content/drive")
DRIVE_RUNS = Path("MyDrive/IRSTD-Research/IRSTD-Pilot/extensions/dnanet-e01-e08")
PROJECT_FILES = (
    "EXPERIMENT_PROTOCOL.md", "notebooks/02_Preprocessing.ipynb", "notebooks/06_DNANet.ipynb",
    "notebooks/dnanet_extension_colab.py", "notebooks/model_reporting.py", "notebooks/pilot_data.py",
    "notebooks/run_experiments.py", "notebooks/training_state.py", LINEAGE.as_posix(),
)


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def paths_at(output, checkpoint, mount):
    return {key: str(path.resolve()) for key, path in {
        "project_root": PROJECT, "asset_root": PROJECT, "drive_mount": mount,
        "dataset_root": PROJECT / "data/raw/IRDST/IRDST_real", "manifest": PROJECT / "data/processed/irdst_pilot_s2026.csv",
        "output_root": output, "checkpoint_root": checkpoint,
    }.items()}


def build_package(destination):
    import pilot_data
    import torch
    import training_state as training
    from prepare_dnanet_extension import assert_same_state, inspect_parents

    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    manifest = PROJECT / pilot_data.MANIFEST
    records = pilot_data.load_manifest(manifest)
    parents, states = inspect_parents()
    lineage = runner.read_json(PROJECT / LINEAGE)
    if lineage["queue"] != runner.dnanet_extension_rows() or len(lineage["arms"]) != len(parents):
        raise ValueError("Lineage queue differs from the fixed continuation pair.")

    staged_files = []
    for arm, parent in zip(lineage["arms"], parents, strict=True):
        run_id = arm["run_id"]
        output = Path("outputs/pilot_extension") / SCOPE / run_id
        checkpoint = Path("checkpoints/pilot_extension") / SCOPE / run_id
        if (arm["staged_output_dir"] != output.as_posix() or arm["staged_checkpoint_dir"] != checkpoint.as_posix()
                or {key: arm[key] for key in parent} != parent):
            raise ValueError(f"Child lineage differs from the verified parent: {run_id}")
        output_owner, checkpoint_owner = output / "run_owner.json", checkpoint / "run.json"
        owner = runner.read_json(PROJECT / checkpoint_owner)
        if owner != runner.read_json(PROJECT / output_owner) or owner["lineage"] != parent:
            raise ValueError(f"Child ownership differs from the prepared lineage: {run_id}")
        staged_files.extend((output_owner, checkpoint_owner))
        for filename in ("last.pt", "best.pt"):
            path = checkpoint / filename
            if file_digest(PROJECT / path) != arm["staged_checkpoint_sha256"][filename]:
                raise ValueError(f"Child checkpoint SHA-256 differs: {path}")
            state = training.load_checkpoint(PROJECT / path)
            original = states[run_id][filename]
            config = original["config"] | {"run_id": run_id, "max_epochs": 8, "resume": "required"}
            if state["config"] != config or training.portable_config(config) != owner["config"]:
                raise ValueError(f"Child checkpoint configuration differs: {path}")
            assert_same_state(original, state | {"config": original["config"]})
            if filename == "last.pt":
                training.verify_extension_progress(state)
            staged_files.append(path)
        print(f"LINEAGE PASS {run_id} · epoch 4 · optimizer step 512 · child equals parent state", flush=True)

    source = PROJECT / "outputs/pilot_preparation/irstd-pilot.zip"
    with TemporaryDirectory(prefix="dnanet-package-", dir=destination.parent) as temporary:
        temporary = Path(temporary)
        bundle = temporary / PACKAGE_NAME
        with ZipFile(source) as frozen, ZipFile(bundle, "x") as archive:
            if frozen.read(pilot_data.MANIFEST.as_posix()) != manifest.read_bytes():
                raise ValueError("Archived and frozen Pilot manifests differ.")
            for name in (*PROJECT_FILES, pilot_data.MANIFEST.as_posix()):
                contents = (PROJECT / name).read_bytes()
                if name.endswith(".ipynb"):
                    notebook = json.loads(contents)
                    for cell in notebook["cells"]:
                        if cell["cell_type"] == "code":
                            cell.update(outputs=[], execution_count=None)
                    contents = json.dumps(notebook, ensure_ascii=False).encode("utf-8")
                archive.writestr(ZipInfo(name), contents)
            for record in records:
                for key in ("image_path", "mask_path"):
                    name = record[key]
                    pilot_data.asset(temporary / pilot_data.DATASET, record, key)
                    archive.writestr(ZipInfo(name), frozen.read(name))
            for path in staged_files:
                with (PROJECT / path).open("rb") as source_file, archive.open(ZipInfo(path.as_posix()), "w") as target:
                    shutil.copyfileobj(source_file, target)
        extracted = temporary / "package"
        with ZipFile(bundle) as archive:
            archive.extractall(extracted)
        subprocess_cpu_preflight(extracted)
        if destination.exists():
            raise FileExistsError(destination)
        bundle.rename(destination)
    print(f"PACKAGE {destination} · {destination.stat().st_size} bytes · SHA-256 {file_digest(destination)}", flush=True)


def subprocess_cpu_preflight(extracted):
    import subprocess
    import sys

    subprocess.run([sys.executable, "-B", "-u", str(extracted / "notebooks/dnanet_extension_colab.py"),
                    "--cpu-preflight"], cwd=extracted, check=True)


def preflight(rows, paths, runtime, gpu=None, *, logs=None):
    assets, _ = runner.pilot_preflight(rows, paths)
    print("ASSETS PASS " + json.dumps(assets), flush=True)
    reports = [runner.extension_preflight_worker(
        row, paths, runtime, gpu, log=logs / f"{row['run_id']}.log" if logs else None,
    ) for row in rows]
    if any(item["updates_executed"] != 0 for item in reports):
        raise ValueError("Preflight must execute zero optimizer updates.")
    if len(reports) == 2:
        first, second = reports
        common = min(first["completed_epoch"], second["completed_epoch"])
        a, b = first["loader_order_and_flip_sha256"], second["loader_order_and_flip_sha256"]
        if (first["train_order_and_flip_sha256"][:common] != second["train_order_and_flip_sha256"][:common]
                or any(a[epoch] != b[epoch] for epoch in a.keys() & b.keys())):
            raise ValueError("Branch order and flip digests disagree.")
    return {"assets": assets, "runs": reports}


def validate_pair(rows, paths):
    if rows != runner.dnanet_extension_rows():
        raise ValueError("Pair verification requires both fixed DNANet configurations.")
    histories = []
    for row in rows:
        verified = runner.inspect_extension_run(row, paths)
        if verified["action"] != "skip" or verified["optimizer_step"] != 1024:
            raise RuntimeError(f"Pair incomplete: {row['run_id']} is {verified['status']} at epoch "
                               f"{verified['completed_epoch']}.")
        output, _ = runner.extension_paths(paths, row)
        histories.append([item["train_order_sha256"] for item in runner.read_rows(output / "history.csv")])
    if len(histories[0]) != 8 or histories[0] != histories[1]:
        raise ValueError("Completed branches differ in their Train order or flips.")
    return histories[0]


def publish_pair(rows, paths, persistent):
    import training_state as training

    order = validate_pair(rows, paths)
    marker = persistent / "pair_complete.json"
    identity = {"run_ids": [row["run_id"] for row in rows], "completed_epoch": 8, "optimizer_steps_each": 1024,
                "train_order_and_flip_sha256": order}
    if marker.exists():
        previous = runner.read_json(marker)
        if any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError("Existing pair marker disagrees with the verified histories.")
    else:
        training.write_json(marker, {**identity, "completed_at": runner.now()})
    print(f"PAIR COMPLETE · 8 epochs · 1024 updates per branch · {persistent}", flush=True)


def inspect_runs(rows, paths):
    results = [runner.inspect_extension_run(row, paths) for row in rows]
    for result in results:
        print("ARTIFACT INSPECTION " + json.dumps(result), flush=True)
    return results


def weighted_preflight(row, paths, persistent, recovered):
    import training_state as training

    runtime = runner.runtime_info()
    gpu = runner.select_gpu(runtime["gpus"], None)
    if gpu is None:
        raise RuntimeError("Select the original Tesla T4 GPU runtime in Colab.")
    lineage = runner.read_json(PROJECT / LINEAGE)
    required, = [arm["required_runtime"] for arm in lineage["arms"] if arm["run_id"] == row["run_id"]]
    print(f"RUNTIME CANDIDATE Python {runtime['python']} · {gpu['name']} · NVIDIA driver {gpu['driver']}", flush=True)
    if (gpu["name"], gpu["driver"], runtime["python"]) != (
        required["cuda_devices"][0][0], required["driver"], required["python_version"],
    ):
        raise RuntimeError(f"Colab runtime differs from the original: Python {required['python_version']}, "
                           f"{required['cuda_devices'][0][0]}, driver {required['driver']}.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    logs = persistent / "preflight" / stamp
    logs.mkdir(parents=True)
    report = preflight([row], paths, runtime, gpu, logs=logs)
    result, = report["runs"]
    output, _ = runner.extension_paths(paths, recovered)
    order = [item["train_order_sha256"] for item in runner.read_rows(output / "history.csv")]
    if (result["train_order_and_flip_sha256"] != order[:result["completed_epoch"]]
            or any(digest != order[int(epoch) - 1] for epoch, digest in
                   result["loader_order_and_flip_sha256"].items())):
        raise ValueError("Weighted branch order or flips differ from the recovered comparison branch.")
    training.write_json(logs / "report.json", report)
    print(f"PREFLIGHT PASS · weighted continuation · zero training updates · reports {logs}", flush=True)
    return runtime, gpu, result


def recovery_launch(persistent, *, mode, colab, authorize_training=False, retry_failed=False):
    import torch
    import training_state as training

    if authorize_training != (mode == "train") or (retry_failed and mode != "train"):
        raise PermissionError("Training requires explicit authorization. Retry applies only to training.")
    if mode in {"train", "preflight"} and not colab:
        raise ValueError("CUDA preflight and training require Colab.")
    torch.set_num_threads(2)
    paths = paths_at(persistent / "outputs", persistent / "checkpoints", DRIVE_ROOT if colab else persistent)
    if colab and runner.current_environment() != "Colab":
        raise RuntimeError("The Drive launcher requires a Colab runtime.")
    runner.verify_paths(paths, "Colab" if colab else "Local")
    rows = runner.dnanet_extension_rows()
    unweighted, weighted = rows
    guard = persistent / ".active-launch"
    if mode == "inspect":
        if guard.exists():
            raise RuntimeError(f"An extension launcher is active: {guard}")
        return inspect_runs(rows, paths)
    if not colab:
        imported = (PROJECT / "outputs/colab_imports").resolve()
        if any(Path(paths[key]).is_relative_to(imported) or imported.is_relative_to(Path(paths[key]))
               for key in ("output_root", "checkpoint_root")):
            raise ValueError("Use a separate working copy for finalization or pair publication.")
    try:
        guard.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"An extension launcher may still be active. Check {guard} before retrying.") from error
    try:
        training.write_json(guard / "session.json", {"pid": os.getpid(), "started": runner.now(), "mode": mode})
        if mode == "verify-pair":
            publish_pair(rows, paths, persistent)
            return
        control, remaining = inspect_runs(rows, paths)
        if mode == "finalize":
            for row, state in zip(rows, (control, remaining), strict=True):
                if state["action"] in {"finalize", "skip"}:
                    print(f"ARTIFACTS VERIFY · {row['run_id']}", flush=True)
                    result = runner.finalize_extension_run(row, paths)
                    print("FINALIZATION " + json.dumps(result), flush=True)
                elif row == unweighted or state["action"] != "resume":
                    raise RuntimeError(f"{row['run_id']}: review the missing completion artifacts.")
            print("FINALIZATION PASS · zero optimizer updates · zero inference batches", flush=True)
            if remaining["action"] == "resume":
                print(f"PAIR PENDING · weighted next epoch {remaining['next_epoch']} / 8", flush=True)
            return
        if control["action"] != "skip":
            raise RuntimeError("Finalize the unweighted branch before the weighted CUDA preflight or training.")
        print(f"SKIP VERIFIED {unweighted['run_id']} · epoch 8 · step 1024", flush=True)
        if remaining["action"] == "skip":
            print(f"SKIP VERIFIED {weighted['run_id']} · epoch 8 · step 1024", flush=True)
            if mode == "train":
                publish_pair(rows, paths, persistent)
            return
        if remaining["action"] != "resume":
            raise RuntimeError("The weighted branch reached epoch 8. Use finalization or review missing reports.")
        if mode == "train" and remaining["status"] == "Failed" and not retry_failed:
            raise RuntimeError("Review the weighted failure before enabling --retry-failed.")
        runtime, gpu, restored = weighted_preflight(weighted, paths, persistent, unweighted)
        if (restored["completed_epoch"], restored["optimizer_step"]) != (
            remaining["completed_epoch"], remaining["optimizer_step"]
        ):
            raise RuntimeError("The committed weighted resume point changed during preflight.")
        if mode == "train":
            queue = [weighted | {"authorize_training": True, "retry_failed": retry_failed}]
            result, = runner.execute_queue(queue, paths, runtime, gpu, dry_run=False)
            if result["status"] != "Completed" and result.get("action") != "Complete":
                raise RuntimeError("The pair is incomplete. Inspect the weighted runner status and log.")
            publish_pair(rows, paths, persistent)
    finally:
        (guard / "session.json").unlink(missing_ok=True)
        guard.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", type=Path)
    action.add_argument("--cpu-preflight", action="store_true")
    for mode in ("inspect", "finalize", "preflight", "train", "verify-pair"):
        action.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--colab", action="store_true")
    location.add_argument("--local-root", type=Path)
    parser.add_argument("--authorize-training", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if bool(args.mode) != bool(args.colab or args.local_root):
        parser.error("Recovery modes require --colab or --local-root.")
    if args.mode in {"train", "preflight"} and not args.colab:
        parser.error("CUDA preflight and training require --colab.")
    if args.authorize_training != (args.mode == "train") or (args.retry_failed and args.mode != "train"):
        parser.error("Training requires --authorize-training. Retry applies only to training.")
    if args.build:
        build_package(args.build.resolve())
    elif args.cpu_preflight:
        paths = paths_at(PROJECT / "outputs/pilot_extension", PROJECT / "checkpoints/pilot_extension", PROJECT)
        report = preflight(runner.dnanet_extension_rows(), paths, {"environment": runner.current_environment()})
        print("CPU PREFLIGHT " + json.dumps(report), flush=True)
    else:
        root = DRIVE_ROOT / DRIVE_RUNS if args.colab else args.local_root.resolve()
        recovery_launch(root, mode=args.mode, colab=args.colab, authorize_training=args.authorize_training,
                        retry_failed=args.retry_failed)
