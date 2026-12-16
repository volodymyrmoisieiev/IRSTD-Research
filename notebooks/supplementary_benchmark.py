"""Bounded disposable runs using the frozen rows and production model kernels."""

import argparse
import csv
import gc
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

import e01_colab_data as cache_data
import e01_full_protocol as protocol
import supplementary_training as runner
import training_state as training
from e01_colab_manual import MountedCheckpoints
from e01_full_checkpoints import Checkpoints
from e01_full_training import FullRun, PauseAtBoundary, PlannedSamples


def benchmark_cache_roles(project, roles):
    path = Path(project) / "data/processed/irdst_e01_gpu_benchmark_samples_v1.csv"
    if training.manifest_digest(path) != "732308ca4115f944c6f6cc51cf373f57807a4b65dc50977e31643ca9808a85d0":
        raise ValueError("The frozen GPU sample manifest differs.")
    subset = {role: [] for role in protocol.TRAIN_ROLES}
    allowed = {(role, row["original_split"], row["image_id"]): row for role in subset
               for row in protocol.authorized_records(roles, role)}
    with path.open(encoding="utf-8", newline="") as file:
        for sample in csv.DictReader(file):
            role = sample["role"]
            row = allowed[(role, sample["original_split"], sample["image_id"])]
            if row not in subset[role]:
                subset[role].append(row)
    return subset


def panel_roles(train_panel, val_panel):
    return {"full_train": [row for row, _ in train_panel], "full_epoch_selection": [row for row, _ in val_panel]}


def seg_loader(panel, data, kernels, config, *, train):
    plan = {"indices": list(range(len(panel))), "flips": [flip for _, flip in panel]} if train else None
    samples = PlannedSamples(len(panel), data["train_sample" if train else "val_sample"], plan=plan)
    return DataLoader(samples, batch_size=config["physical_batch_size"] if train else 1,
                      collate_fn=kernels["collate_segmentation"], pin_memory=config["pin_memory"],
                      generator=torch.Generator().manual_seed(config["seed"]))


def recovery_probe(variant, ns, stack, cache, device, panels, path, work, *, mounted, config, kernels=None):
    results = {}
    events = []
    separate = path / "generations"
    work.mkdir()
    config = config.copy()
    # Exactly two accumulation windows and one held-out, authorized validation frame.
    train_panel, val_panel = panels["train_720"][:8], panels["val_720"][:1]
    rows = [row for row, _ in train_panel]
    role_subset = panel_roles(train_panel, val_panel)
    identity = {"purpose": "disposable supplementary recovery", "variant": variant, "train_size": len(rows),
                "config": config}

    def emit(event, **values):
        if event in {"checkpoint_verified", "checkpoint_rejected", "resume"}:
            events.append({"event": event, **values})

    def make_store(folder):
        folder.mkdir(exist_ok=True)
        return (MountedCheckpoints(folder, separate, identity, emit) if mounted
                else Checkpoints(separate, identity, emit))

    if not mounted:
        separate.mkdir()

    def make_seg(bundle, kernels, data, journal):
        return FullRun(*bundle, device, config, kernels, data, journal, path, emit)

    def start_seg(trainer):
        trainer.state = {"completed_epoch": 0, "history": [], "progress": protocol.initial_progress(),
                         "global_optimizer_step": 0, "optimizer_attempts": 0, "overflow_total": 0, "reviews": {}}
        trainer.start_epoch(1)
        trainer.save()

    def step_seg(trainer, *, pause=False):
        trainer.pause_request = (lambda: "disposable_interrupt" if trainer.cursor["samples"] == 4 else None
                                 ) if pause else (lambda: None)
        try:
            trainer.kernels["train_epoch"](trainer.model, trainer.loader(optimize=True), trainer.optimizer,
                                            trainer.scaler, device, config, full=trainer)
        except PauseAtBoundary:
            if not pause or trainer.cursor["samples"] != 4:
                raise

    def seg_values(trainer):
        return {"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                "scheduler": trainer.scheduler.state_dict(), "scaler": trainer.scaler.state_dict(),
                "rng": training.rng_state(cuda=device.type == "cuda")}

    store = make_store(work / "first")
    store.open(new=True)
    if variant.startswith("yolo"):
        state = ns["scratch_state"](len(rows))
        ns["commit"](store, state, stack)
        ns["train_chunk"](stack, rows, state, stop=4)
        # Exercise scheduler restoration with a changed state without counting an extra optimizer update.
        stack[3].step(0.25)
        ns["commit"](store, state, stack)
        first = store.source
        ns["train_chunk"](stack, rows, state)
        ns["commit"](store, state, stack)
        expected = ns["snapshot"](stack)
    else:
        data = runner.segmentation_data(cache, role_subset, kernels, "prepare_segformer_sample", verify_layout=False)
        trainer = make_seg(stack, kernels, data, store)
        start_seg(trainer)
        step_seg(trainer, pause=True)
        stack[2].step(0.25)
        trainer.save()
        first = store.source
        step_seg(trainer)
        state = trainer.state
        expected = seg_values(trainer)
    expected_progress = {key: state[key] for key in ("phase", "global_optimizer_step", "optimizer_attempts",
                                                     "overflow_total", "history", "progress")}
    if state["phase"] != "post_train":
        raise RuntimeError("The recovery probe did not reach post-training.")

    # Make the newest payload corrupt after its publication and require rollback to the previous window.
    store.backend.payload(store.source).write_bytes(b"disposable corruption fixture")
    fallback = make_store(work / "replacement")
    if variant.startswith("yolo"):
        resumed = ns["make_stack"](config["physical_batch_size"], seed=config["seed"] + 1)
        saved = fallback.open(new=False, verify_state=lambda value: ns["restore_state"](value, resumed, len(rows)))
        restored_updates = saved["cursor"]["updates"]
        restored = ns["restore_state"](saved, resumed, len(rows))
        ns["train_chunk"](resumed, rows, restored)
        ns["commit"](fallback, restored, resumed)
        actual = ns["snapshot"](resumed)
    else:
        bundle, kernels, data, _ = runner.prepare_segformer(config.copy(), device, cache, role_subset)
        resumed = make_seg(bundle, kernels, data, fallback)
        saved = fallback.open(new=False, verify_state=resumed.restore)
        restored_updates = saved["cursor"]["updates"]
        step_seg(resumed)
        restored = resumed.state
        actual = seg_values(resumed)
    equality = {key: ns["same_value"](expected[key], actual[key]) for key in expected}
    equality["cursor"] = all(state["cursor"][key] == restored["cursor"][key]
                             for key in ("samples", "pixels", "microbatches", "groups", "updates", "overflows", "sums"))
    equality["progress_and_history"] = all(restored[key] == value for key, value in expected_progress.items())
    equality["corruption_fallback"] = saved["generation"] == first["id"]
    check = make_store(work / "readback")
    durable = check.open(new=False)
    equality["post_train_reopen_without_updates"] = (
        durable["phase"] == "post_train" and durable["optimizer_attempts"] == 2 and durable["history"] == [])
    execution = {"mode": "continue", "approval": "disposable", "pause_after_epoch": 1,
                 "initial_reviewed": [], "no_feasible_reviewed": []}
    if variant.startswith("yolo"):
        reports = path / "reports"
        val_rows = [row for row, _ in val_panel]
        reports.mkdir()
        original = ns["train_rows"], ns["val_rows"]
        ns.update(train_rows=rows, val_rows=val_rows)
        try:
            # The first callback is post-train; the second is inside FP32 validation.
            callbacks = iter((None, "disposable_validation_interrupt"))
            paused = runner.fit_yolo(ns, resumed, make_store(work / "paused-val"), execution, "disposable",
                                     reports, lambda: next(callbacks, None), emit, new=False)
            finished = runner.fit_yolo(ns, resumed, make_store(work / "finished-val"), execution, "disposable",
                                       reports, lambda: None, emit, new=False)
        finally:
            ns["train_rows"], ns["val_rows"] = original
        optimizer_count = "optimizer_updates"
    else:
        resumed.store = make_store(work / "paused-val")
        callbacks = iter((None, "disposable_validation_interrupt"))
        resumed.pause_request = lambda: next(callbacks, None)
        paused = resumed.fit(execution, new=False)
        resumed.store = make_store(work / "finished-val")
        resumed.pause_request = lambda: None
        finished = resumed.fit(execution, new=False)
        optimizer_count = "global_optimizer_step"
    equality["validation_pause_preserves_train"] = (
        paused["phase"] == "post_train" and paused["completed_epoch"] == 0
        and finished["phase"] == "epoch_complete" and finished["completed_epoch"] == 1
        and paused[optimizer_count] == finished[optimizer_count] == expected_progress["global_optimizer_step"])
    results.update(exact=equality, successful_updates=state["global_optimizer_step"] + restored["cursor"]["updates"]
                   - restored_updates, journal_events=events, mounted=mounted)
    if not all(equality.values()):
        raise RuntimeError(f"Disposable recovery equality failed: {equality}")
    return results


def run_benchmark(output, cache, weights, device, *, deadline, local=False, work=None, recovery_only=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "benchmark.json"
    if target.exists():
        raise FileExistsError("Select a new disposable benchmark ID.")
    results = {"status": "running", "gpu": torch.cuda.get_device_name(device), "scientific_optimizer_updates": 0,
               "variants": {}}

    def publish():
        training.write_json(target, results)

    def guard():
        if time.monotonic() >= deadline:
            raise PauseAtBoundary("benchmark_session_time_limit")

    publish()
    started = time.monotonic()
    try:
        ns, _ = runner.load_yolo(cache, device, benchmark=True)
        panels = ns["benchmark_panels"]()
        variants = ("yolo-coco", "segformer-imagenet") if local else tuple(runner.CONFIGURATIONS)
        for variant in variants:
            guard()
            entry = results["variants"][variant] = {"status": "running", "attempts": []}
            publish()
            config = runner.frozen_config(variant)
            lineage, initializer, _ = runner.initialization(variant, weights, lambda *_args, **_values: None)
            entry["initialization"] = lineage
            candidates = [(config["amp"], config["amp_initial_scale"])]
            if local and variant == "segformer-imagenet" and config["amp"]:
                candidates += [(True, 32), (False, 1)]
            try:
                for amp, scale in candidates:
                    guard()
                    conf = config | {"amp": amp, "amp_initial_scale": scale}
                    series = {"amp": amp, "scale": scale, "panels": {}}
                    entry["attempts"].append(series)
                    try:
                        if variant.startswith("yolo"):
                            ns["CONFIG"].update(conf | {"optimizer": ns["CONFIG"]["optimizer"]})
                            stack = ns["make_stack"](conf["physical_batch_size"], initialize=initializer)
                        else:
                            subset = panel_roles(panels["stress_largest"], panels["val_720"])
                            stack, kernels, _, _ = runner.prepare_segformer(conf, device, cache, subset, initializer)

                        def train_panel(name):
                            guard()
                            panel = panels[name]
                            if variant.startswith("yolo"):
                                record = ns["measure_train"](stack, panel)
                                record["attempts"] = record["updates"] + record["overflows"]
                            else:
                                model, optimizer, _, scaler = stack
                                before = scaler.get_scale()
                                data = runner.segmentation_data(cache, panel_roles(panel, []), kernels, "prepare_segformer_sample",
                                                                verify_layout=False)
                                loader = seg_loader(panel, data, kernels, conf, train=True)
                                losses, profile, updated, skipped = kernels["train_epoch"](
                                    model, loader, optimizer, scaler, device, conf)
                                optimizer.zero_grad(set_to_none=True)
                                record = profile | {"loss": losses["loss"], "attempts": updated + skipped,
                                    "updates": updated, "overflows": skipped, "amp_scale_before": before,
                                    "amp_scale_after": scaler.get_scale(), "updates_per_s": updated / profile["train_time_s"],
                                    "all_parameters_finite": all(torch.isfinite(x).all().item() for x in model.parameters())}
                            record["skipped"] = record["overflows"]
                            record["loss_finite"] = math.isfinite(record["loss"])
                            record["all_window_gradients_finite"] = record["overflows"] == 0
                            series["panels"][name] = record
                            publish()
                            if record["attempts"] != math.ceil(len(panel) / 4):
                                raise RuntimeError("Measured optimizer coverage differs from the frozen panel.")
                            return record

                        stress = None if recovery_only else train_panel("stress_largest")
                        if stress and (stress["overflows"] or not stress["all_parameters_finite"] or not stress["loss_finite"]):
                            series["status"] = "failed_largest_frame_stability"
                            publish()
                            if local and variant == "segformer-imagenet" and (amp, scale) != candidates[-1]:
                                del stack
                                gc.collect()
                                torch.cuda.empty_cache()
                                continue
                            raise FloatingPointError("The largest-frame panel failed.")
                        for panel in (() if recovery_only else ("warm_mixed", "train_720", "train_934", "train_992", "short_tail")):
                            measured = train_panel(panel)
                            if measured["overflows"] or not measured["all_parameters_finite"]:
                                raise FloatingPointError(f"Numerical instability in {panel}.")
                        for name in (() if recovery_only else ("val_720", "val_934", "val_992")):
                            guard()
                            panel = panels[name]
                            if variant.startswith("yolo"):
                                _, model, _, _, _, criterion = stack
                                loader = ns["make_e02_loader"]([row for row, _ in panel], conf, optimize=False)
                                _, _, _, _, profile = ns["score_epoch"](model, loader, conf, criterion,
                                                                        pause_request=lambda: guard())
                            else:
                                data = runner.segmentation_data(cache, panel_roles([], panel), kernels,
                                                                "prepare_segformer_sample", verify_layout=False)
                                loader = seg_loader(panel, data, kernels, conf, train=False)
                                _, _, profile = kernels["validate_epoch"](stack[0], loader, device, conf)
                            series["panels"][name] = profile
                            publish()
                        guard()
                        with TemporaryDirectory(prefix=".checkpoint-probe-", dir=output) as persistent:
                            with TemporaryDirectory(prefix="supplementary-probe-", dir=work) as temporary:
                                recovery = recovery_probe(
                                    variant, ns, stack, cache, device, panels, Path(persistent), Path(temporary) / "work",
                                    mounted=not local or recovery_only, config=stack[0] if variant.startswith("yolo") else conf,
                                    kernels=None if variant.startswith("yolo") else kernels)
                        entry["recovery"] = recovery
                        series["status"] = entry["status"] = "passed"
                        del stack
                        gc.collect()
                        torch.cuda.empty_cache()
                        break
                    except (torch.OutOfMemoryError, FloatingPointError) as error:
                        series["failure"] = str(error)
                        publish()
                        if not (local and variant == "segformer-imagenet" and (amp, scale) != candidates[-1]):
                            raise
                        stack = None
                        gc.collect()
                        torch.cuda.empty_cache()
            except (RuntimeError, OSError, ValueError, FloatingPointError) as error:
                entry.update(status="failed", error=f"{type(error).__name__}: {error}")
            finally:
                stack = None
                gc.collect()
                torch.cuda.empty_cache()
                publish()
        results["status"] = "passed" if all(entry["status"] == "passed" for entry in results["variants"].values()) else "failed"
    except PauseAtBoundary as pause:
        results.update(status="partial", reason=str(pause))
    except Exception as error:
        results.update(status="failed", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        results["elapsed_s"] = time.monotonic() - started
        publish()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--recovery-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 900:
        parser.error("Use a bounded local run of at most 900 seconds.")
    report = run_benchmark(args.output, args.cache, runner.PROJECT / "data", runner.configure_device("RTX 3050"),
                           deadline=time.monotonic() + args.seconds, local=True, recovery_only=args.recovery_only)
    print(report["status"])
