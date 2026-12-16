"""Verify and stage the isolated DNANet epoch 4 → 8 continuation on CPU."""

import argparse
import copy
import json
from pathlib import Path
import uuid

import torch

import pilot_data
import run_experiments as runner
import training_state as training


PROJECT = Path(__file__).resolve().parent.parent
AUDIT = PROJECT / "outputs/pilot_comparison/e01_artifact_verification.json"
PARENT_ROOT = PROJECT / "checkpoints/colab_pilot"
OUTPUT_ROOT = PROJECT / "outputs/pilot_extension"
CHECKPOINT_ROOT = PROJECT / "checkpoints/pilot_extension"
MANIFEST = PROJECT / pilot_data.MANIFEST


def assert_same_state(original, staged):
    if torch.is_tensor(original):
        torch.testing.assert_close(staged, original, rtol=0, atol=0, equal_nan=True)
    elif isinstance(original, dict):
        if original.keys() != staged.keys():
            raise ValueError("Checkpoint keys changed during preparation.")
        for key, value in original.items():
            assert_same_state(value, staged[key])
    elif isinstance(original, (tuple, list)):
        for value, prepared in zip(original, staged, strict=True):
            assert_same_state(value, prepared)
    elif original != staged:
        raise ValueError("Checkpoint data changed during preparation.")


def inspect_parents():
    manifest = pilot_data.load_manifest(MANIFEST)
    audit = {item["run_id"]: item for item in runner.read_json(AUDIT)["runs"]}
    plan, parents = [], {}
    for row in runner.dnanet_extension_rows():
        run_id = row["run_id"]
        parent_id = run_id.removesuffix("-e08")
        parent = PARENT_ROOT / "dnanet/pilot/E01" / parent_id
        owner = runner.read_json(parent / "run.json")
        complete = runner.read_json(parent / "complete.json")
        previous = audit[parent_id]
        if owner["run_uuid"] != previous["run_uuid"] or complete["global_optimizer_step"] != 512:
            raise ValueError(f"Incomplete or different parent run: {parent_id}")
        files = {}
        for record in previous["checkpoint_files"]:
            name = Path(record["file"]).name
            path = parent / name
            if path != PROJECT / record["file"] or pilot_data.digest(path) != record["sha256"]:
                raise ValueError(f"Parent checkpoint differs: {path}")
            files[name] = {**record, "role": "resume" if name == "last.pt" else "inherited_incumbent"}
        last = training.load_checkpoint(parent / "last.pt")
        training.validate_checkpoint(last, owner["config"], pilot_data.PILOT_SHA256)
        if (last["completed_epoch"] != 4 or last["global_optimizer_step"] != 512
                or last["config"]["run_id"] != parent_id or last["config"]["max_epochs"] != 4
                or last["config"]["pos_weight"] != row["pos_weight"]
                or last["progress"]["best_epoch"] != complete["best_epoch"] or last["progress"]["early_stopped"]
                or any(epoch["amp_overflows"] for epoch in last["history"])
                or not last["rng"]["torch_cuda"] or not last["scaler"] or not last["scheduler"]):
            raise ValueError(f"Parent cannot continue exactly: {parent_id}")
        for role in ("train", "validation"):
            ids = [record["image_id"] for record in manifest if record["pilot_role"] == role]
            if last["sampling"][f"{role}_ids"] != ids:
                raise ValueError(f"Parent sampling differs: {parent_id}")
        best = training.load_checkpoint(parent / "best.pt")
        training.validate_checkpoint(best, owner["config"], pilot_data.PILOT_SHA256)
        if (best["completed_epoch"] != last["progress"]["best_epoch"]
                or best["progress"]["best_metric"] != last["progress"]["best_metric"]
                or best["config"] != last["config"]):
            raise ValueError(f"Parent incumbent differs: {parent_id}")
        lineage = {"run_id": run_id, "parent_run_id": parent_id, "parent_run_uuid": owner["run_uuid"],
                   "parent_checkpoint_files": files, "manifest_sha256": pilot_data.PILOT_SHA256,
                   "first_new_epoch": 5, "last_new_epoch": 8, "initial_optimizer_step": 512,
                   "expected_final_optimizer_step": 1024, "parent_best_epoch": complete["best_epoch"],
                   "initial_model_sha256": last["sampling"]["initial_model_sha256"],
                   "parent_order_and_flip_hashes": [epoch["train_order_sha256"] for epoch in last["history"]],
                   "required_runtime": last["runtime"], "parent_config": owner["config"],
                   "parent_next_lr": last["optimizer"]["param_groups"][0]["lr"],
                   "parent_amp_scale": last["scaler"]["scale"]}
        plan.append(lineage)
        parents[run_id] = {"last.pt": last, "best.pt": best}
    first, second = plan
    if (not training.runtime_matches(first["required_runtime"], second["required_runtime"])
            or first["initial_model_sha256"] != second["initial_model_sha256"]
            or first["parent_order_and_flip_hashes"] != second["parent_order_and_flip_hashes"]):
        raise ValueError("Parents are not a matched pair.")
    return plan, parents


def stage(plan, parents):
    children = []
    for lineage in plan:
        run_id = lineage["run_id"]
        relative = Path("dnanet/pilot/E01") / run_id
        output = OUTPUT_ROOT / relative
        checkpoint = CHECKPOINT_ROOT / relative
        if output.exists() or checkpoint.exists():
            raise FileExistsError(f"Child scope already exists: {run_id}")
        children.append((lineage, output, checkpoint))
    # A child becomes resumable only after all checkpoint and owner files are ready.
    for lineage, output, checkpoint in children:
        run_id = lineage["run_id"]
        states = parents[run_id]
        original = states["last.pt"]["config"]
        config = {**original, "run_id": run_id, "max_epochs": 8, "resume": "required"}
        owner = {"config": training.portable_config(config), "manifest_sha256": pilot_data.PILOT_SHA256,
                 "run_uuid": uuid.uuid4().hex, "lineage": lineage}
        output.mkdir(parents=True)
        checkpoint.mkdir(parents=True)
        with training.run_lock(checkpoint), training.run_lock(output):
            for name, state in states.items():
                prepared = copy.copy(state)
                prepared["config"] = config.copy()

                def verify(path):
                    reopened = training.load_checkpoint(path)
                    training.validate_checkpoint(reopened, config, pilot_data.PILOT_SHA256)
                    assert_same_state(state, reopened | {"config": state["config"]})

                training.atomic_write(checkpoint / name, lambda path: torch.save(prepared, path), verify)
            training.write_json(output / "run_owner.json", owner)
            training.write_json(checkpoint / "run.json", owner)
        # Exercise the regular resume path without creating a model, optimizer or data loader.
        last = training.open_run(output, checkpoint, config, pilot_data.PILOT_SHA256)
        best = training.load_best(checkpoint, last, config, pilot_data.PILOT_SHA256)
        if last["completed_epoch"] != 4 or best["completed_epoch"] != lineage["parent_best_epoch"]:
            raise ValueError(f"Child starts from the wrong checkpoint: {run_id}")
        lineage["staged_output_dir"] = output.relative_to(PROJECT).as_posix()
        lineage["staged_checkpoint_dir"] = checkpoint.relative_to(PROJECT).as_posix()
        lineage["staged_checkpoint_sha256"] = {name: pilot_data.digest(checkpoint / name) for name in states}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true", help="Write new child scopes. This never launches training.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan, parents = inspect_parents()
    if args.stage:
        stage(plan, parents)
        report = PROJECT / "outputs/post_pilot/dnanet_extension_lineage.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        training.write_json(report, {"status": "Staged", "queue": runner.dnanet_extension_rows(), "arms": plan})
    print(json.dumps({"status": "Staged" if args.stage else "Verified parents",
                      "run_ids": [row["run_id"] for row in plan]}, indent=2))
