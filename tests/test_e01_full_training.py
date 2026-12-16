"""CPU regression and interruption scenarios for frozen E01 Full Training."""

import errno
import json
import math
import os
import random
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "notebooks"))

import e01_full_checkpoints as checkpoints
import e01_full_protocol as protocol
import e01_full_training as full
import run_experiments as runner
import training_state as training


SYNTHETIC_UPDATES = 0
ARCHITECTURE_CHECKPOINTS = {}


class CutPower(RuntimeError):
    pass


class Tick:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value

    def tick(self):
        self.value += 901


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(1, 1, 1)

    def forward(self, image):
        logits = self.head(image) + 2.0
        if self.training:
            logits = logits + torch.rand_like(logits) * 0.03 + (random.random() + np.random.random()) * 0.01
        return logits


def frame(index, flip, side=8):
    width = side if side == 32 else side - (index % 2)
    image = (torch.arange(side * width, dtype=torch.float32).reshape(1, side, width) + index) / (side * side)
    target = torch.zeros_like(image)
    target[:, side // 2, width // 2] = 1.0
    if flip:
        image, target = image.flip(-1), target.flip(-1)
    return {"image": image, "target": target, "valid_mask": torch.ones_like(image, dtype=torch.bool),
            "metadata": {"image_id": f"{index:08}", "original_shape": (side, width), "flipped": flip}}


def recorded_frame(index, flip, folder):
    (folder / f"{index:08}").touch()
    return frame(index, flip)


def spawn_collate(samples):
    batch = {}
    for key in ("image", "target", "valid_mask"):
        width = max(sample[key].shape[-1] for sample in samples)
        batch[key] = torch.stack([torch.nn.functional.pad(sample[key], (0, width - sample[key].shape[-1]))
                                  for sample in samples])
    batch["metadata"] = [sample["metadata"] for sample in samples]
    return batch


def execution(initial=2, *, mode="initial", reviewed=(), cap=None):
    return {"approval": "synthetic-only", "mode": mode, "initial_epochs": initial,
            "initial_reviewed": list(reviewed), "no_feasible_reviewed": [], "pause_after_epoch": cap}


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), "Tensor states differ"
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), (left.keys(), right.keys())
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            assert_equal(first, second)
    else:
        assert left == right, (left, right)


def scientific_history(rows):
    return [{key: value for key, value in row.items()
             if not (key.endswith("_s") or "_per_second" in key or "_peak_" in key)} for row in rows]


class SyntheticRun:
    def __init__(self, root, *, architecture=None, initial=2, batch=2, accumulation=2, size=9, workers=0,
                 on_event=None, ticker=None, backend=None, overflow_at=None, pause_request=None, device="cpu"):
        root = Path(root)
        self.directory, self.output = root / "checkpoints", root / "output"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(exist_ok=True)
        self.events, self.consumed = [], []
        self.clock = ticker or Tick()
        self.on_event = on_event
        slug = architecture or "unet"
        source = next(name for name, key, _, _ in runner.MODELS.values() if key == slug)
        kernels, name, _, _ = full.notebook_kernels(PROJECT / "notebooks" / source, slug)
        device = torch.device(device)
        cuda = device.type == "cuda"
        config = {
            "stage": "Full", "model": slug, "seed": 2026, "initial_epochs": initial, "max_epochs": 12,
            "physical_batch_size": batch, "accumulation_steps": accumulation, "amp": cuda,
            "validation_amp": cuda, "validation_batch_size": 2, "pin_memory": False, "workers": workers,
            "selection": protocol.SELECTION, "pos_weight": 1000.0,
        }
        training.seed_randomness(config["seed"], cuda=cuda)
        model = kernels[name](**kernels["MODEL_CONFIG"]) if architecture else TinyModel()
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **protocol.POLICY["scheduler"])
        scaler = torch.amp.GradScaler(device.type, enabled=True, init_scale=128, growth_interval=2)
        data = {"train_size": size, "val_size": 2, "train_ids": [f"{index:08}" for index in range(size)],
                "train_sample": frame, "val_sample": frame}
        if architecture:
            data.update(train_sample=partial(frame, side=32), val_sample=partial(frame, side=32))
        self.identity = {"config": config, "manifest": "synthetic-only", "runtime": str(device), "train_size": size}
        self.store = checkpoints.Checkpoints(self.directory, self.identity, self.emit, backend=backend)
        self.run = full.FullRun(model, optimizer, scheduler, scaler, device, config, kernels, data, self.store,
                                self.output, self.emit, clock=self.clock, pause_request=pause_request,
                                window_observer=self.observe_window)
        if overflow_at is not None:
            apply = kernels["apply_accumulated_gradients"]

            def controlled_overflow(model, optimizer, scaler):
                if self.run.state["optimizer_attempts"] + 1 == overflow_at:
                    next(parameter.grad for parameter in model.parameters() if parameter.grad is not None).fill_(math.inf)
                return apply(model, optimizer, scaler)

            kernels["apply_accumulated_gradients"] = controlled_overflow

    def observe_window(self, window, updated):
        global SYNTHETIC_UPDATES
        SYNTHETIC_UPDATES += int(updated)
        for batch in window:
            for index, info in enumerate(batch["metadata"]):
                self.consumed.append((info["image_id"], info["flipped"], float(batch["image"][index, 0, 0, 0])))
        self.clock.tick()

    def emit(self, event, **fields):
        self.events.append({"event": event, **fields})
        if self.on_event is not None:
            self.on_event(self, event, fields)

    def fit(self, approval=None, *, new=True, finalize_only=False):
        return self.run.fit(approval or execution(self.identity["config"]["initial_epochs"]),
                            new=new, finalize_only=finalize_only)

    def snapshot(self):
        return self.store.load(self.store.source)


class FullProtocolTests(unittest.TestCase):
    def test_authorization_and_frozen_configs(self):
        for name, (_, slug, _, variant) in runner.MODELS.items():
            if variant:
                continue
            row = dict(model=name, experiment="E01", stage="Full", run_id="future", seed=2026,
                       preprocessing="IR", authorize_training=True, full_authorization="future",
                       physical_batch_size=1, accumulation_steps=4, max_epochs=50, resume="new")
            with self.assertRaises(PermissionError):
                runner.check_authorization(row)
            row["full_execution"] = dict(execution(3), run_id="future", benchmark_review="fixture",
                                         precision_review="fixture")
            runner.check_authorization(row)
            effective = protocol.effective_config(row, slug)
            self.assertEqual((effective["max_epochs"], effective["initial_epochs"], effective["pos_weight"]), (50, 3, 1000))
            self.assertEqual(effective["learning_rate"], 0.0003 if slug == "segformer" else 0.001)
            with self.assertRaises(ValueError):
                protocol.effective_config({**row, "max_epochs": 3}, slug)
            with self.assertRaises(PermissionError):
                protocol.effective_config({**row, "physical_batch_size": 4, "accumulation_steps": 1}, slug)

    def test_real_metadata_roles_only(self):
        base = PROJECT / "data/processed"
        roles, signature = protocol.read_roles(base / "irdst_real_splits.csv",
                                               base / "irdst_joint_confirmation_roles_s20261129_v1.csv")
        self.assertEqual({key: len(rows) for key, rows in roles.items()},
                         {"full_train": 27038, "full_epoch_selection": 3020})
        self.assertIn("ordered_roles_sha256", signature)
        for name in set(protocol.POLICY["role_sizes"]) - protocol.TRAIN_ROLES:
            with self.assertRaises(PermissionError):
                protocol.authorized_records(roles, name)
        with self.assertRaises(ValueError):
            protocol.read_roles(base / "irdst_real_splits.csv", base / "irdst_real_splits.csv")

    def test_cache_only_permits_allowlisted_paths(self):
        with TemporaryDirectory() as temporary:
            cache = Path(temporary).resolve()
            records = {"full_epoch_selection": [], "full_train": [{
                "original_split": "train", "image_id": "00000001",
                **{f"{kind}_path": (protocol.DATASET_PREFIX / folder / "train/00000001.png").as_posix()
                   for kind, folder in (("image", "images"), ("mask", "masks"))},
            }]}
            for field in ("image_path", "mask_path"):
                path = protocol.cache_path(cache, records["full_train"][0], field)
                path.parent.mkdir(parents=True)
                path.touch()
            self.assertEqual(protocol.verify_cache(cache, records), cache)
            (cache / "images/train/00000002.png").touch()
            with self.assertRaises(PermissionError):
                protocol.verify_cache(cache, records)

    def test_grid_inclusive_and_feasibility(self):
        kernels, *_ = full.notebook_kernels(PROJECT / "notebooks/05_UNet.ipynb", "unet")
        selection = protocol.SELECTION
        self.assertEqual(selection["thresholds"],
                         [k / 20 for k in range(1, 20)] + [.96, .97, .98, .99, .995, .999])
        metrics = kernels["SegmentationMetrics"](selection["thresholds"], (1, 3, 5))
        target = np.zeros((1, 1, 16, 16), dtype=bool)
        target[0, 0, 4, 4] = True
        value = np.zeros_like(target, dtype=np.float32)
        value[0, 0, 4, 4] = np.float32(.995)
        value[0, 0, 13, 13] = np.float32(.999)
        metrics.update(value, target, np.ones_like(target), [{"original_shape": (16, 16)}], from_logits=False)
        report = protocol.summarize_sweep(metrics, kernels["metric_results"](metrics))
        self.assertEqual(report["operating_points"]["1.00"]["point"]["fp"], 1)
        self.assertEqual(next(point for point in report["points"] if point["threshold"] == .995)["tp"], 1)
        self.assertIsNone(report["operating_points"]["0.50"]["point"])
        self.assertEqual(report["operating_points"]["0.50"]["reason"], "all_points_over_budget")
        value.fill(0)
        blank = kernels["SegmentationMetrics"](selection["thresholds"], (1, 3, 5))
        blank.update(value, target, np.ones_like(target), [{"original_shape": (16, 16)}], from_logits=False)
        result = protocol.summarize_sweep(blank, kernels["metric_results"](blank))
        self.assertIsNone(result["operating_points"]["1.00"]["point"])
        self.assertEqual(result["operating_points"]["1.00"]["reason"], "no_true_positive_at_budget")

    def test_rank_counts_and_ties(self):
        point = {"tp": 3, "fp": 3, "fn": 2, "images": 10, "threshold": 0.5, "epoch": 1}
        same_f1 = {**point, "fp": 2, "fn": 3, "epoch": 2}
        self.assertGreater(protocol.rank(same_f1), protocol.rank(point))
        self.assertGreater(protocol.rank({**same_f1, "threshold": 0.4}), protocol.rank(same_f1))
        self.assertGreater(protocol.rank(same_f1), protocol.rank({**same_f1, "epoch": 3}))
        huge = {**point, "tp": 10**18, "fp": 0, "fn": 1}
        self.assertEqual(float(protocol.score(huge)), 1.0)
        self.assertLess(protocol.rank(huge), protocol.rank({**huge, "fn": 0}))

    def test_scheduler_and_early_stopping_with_undefined_epochs(self):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **protocol.POLICY["scheduler"])
        progress = protocol.initial_progress()
        point = {"tp": 3, "fp": 3, "fn": 2, "images": 10, "threshold": 0.5}
        protocol.observe_epoch(progress, scheduler, 1, None)
        self.assertEqual((scheduler.last_epoch, progress["without_improvement"]), (0, 0))
        self.assertTrue(protocol.observe_epoch(progress, scheduler, 2, point))
        self.assertTrue(protocol.observe_epoch(progress, scheduler, 3, {**point, "fp": 2, "fn": 3}))
        self.assertEqual((scheduler.num_bad_epochs, progress["without_improvement"]), (1, 1))
        for epoch in range(4, 6):
            protocol.observe_epoch(progress, scheduler, epoch, None)
        self.assertEqual(optimizer.param_groups[0]["lr"], .001)
        protocol.observe_epoch(progress, scheduler, 6, None)
        self.assertEqual(optimizer.param_groups[0]["lr"], .0005)
        for epoch in range(7, 13):
            protocol.observe_epoch(progress, scheduler, epoch, None)
            self.assertEqual(progress["early_stopped"], epoch == 12)
        self.assertEqual(progress["best_point"]["epoch"], 3)

    def test_min_max_review_separate_from_execution_cap(self):
        progress = protocol.initial_progress()
        config = {"initial_epochs": 3, "max_epochs": 50}
        self.assertEqual(protocol.boundary_status(config, execution(3), 3, progress), ("Paused", "initial_review"))
        continuation = execution(3, mode="continue", reviewed=[3])
        self.assertEqual(protocol.boundary_status(config, continuation, 12, progress), ("Paused", "no_feasible_review"))
        continuation["no_feasible_reviewed"] = [12]
        self.assertEqual(protocol.boundary_status(config, continuation, 49, progress), ("Running", None))
        self.assertEqual(protocol.boundary_status(config, continuation, 50, progress), ("Ended", "no_feasible_candidate"))
        progress["best_point"] = {"epoch": 22}
        self.assertEqual(protocol.boundary_status(config, continuation, 50, progress), ("Completed", "maximum_epochs"))
        continuation["pause_after_epoch"] = 20
        self.assertEqual(protocol.boundary_status(config, continuation, 20, progress), ("Paused", "execution_budget"))


class FullInterruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def compare(self, reference, resumed):
        left, right = reference.snapshot(), resumed.snapshot()
        for key in ("model", "optimizer", "scheduler", "scaler", "rng", "plan", "progress",
                    "global_optimizer_step", "optimizer_attempts", "overflow_total", "reviews", "learning_rates"):
            assert_equal(left[key], right[key])
        assert_equal(scientific_history(left["history"]), scientific_history(right["history"]))
        ignored = {"train_profile"}
        assert_equal({key: value for key, value in left["cursor"].items() if key not in ignored},
                     {key: value for key, value in right["cursor"].items() if key not in ignored})
        self.assertEqual([row["epoch"] for row in right["history"]], list(range(1, right["completed_epoch"] + 1)))

    def test_resume_at_distinct_boundaries_and_short_final_group(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = SyntheticRun(root / "reference")
            self.assertEqual(reference.fit()["reason"], "initial_review")
            for stop in (4, 8, 9):
                def interrupt(fixture, event, fields):
                    if event == "checkpoint_verified" and fixture.run.state["epoch"] == 1 and fixture.run.cursor["samples"] == stop:
                        raise CutPower(f"after {stop} samples")

                directory = root / str(stop)
                attempt = SyntheticRun(directory, on_event=interrupt)
                with self.assertRaisesRegex(CutPower, str(stop)):
                    attempt.fit()
                saved = attempt.snapshot()
                self.assertEqual(saved["cursor"]["samples"], stop)
                resumed = SyntheticRun(directory)
                resumed.fit(execution(mode="continue"), new=False)
                self.compare(reference, resumed)
                self.assertEqual(attempt.consumed + resumed.consumed, reference.consumed)

    def test_epoch_resume_review_and_budget(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            first = SyntheticRun(directory, initial=1)
            self.assertEqual(first.fit()["completed_epoch"], 1)
            blocked = SyntheticRun(directory, initial=1)
            self.assertEqual(blocked.fit(execution(1, mode="continue"), new=False)["reason"], "initial_review")
            self.assertEqual(blocked.consumed, [])
            approved = SyntheticRun(directory, initial=1)
            record = approved.fit(execution(1, mode="continue", reviewed=[1], cap=2), new=False)
            self.assertEqual((record["reason"], record["completed_epoch"], len(approved.consumed)),
                             ("execution_budget", 2, 9))
            self.assertEqual(approved.snapshot()["reviews"]["initial_reviewed"]["epoch"], 1)

    def test_corrupt_latest_explicitly_rolls_back_whole_state(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = SyntheticRun(root / "reference")
            reference.fit()

            def interrupt(fixture, event, fields):
                if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 8:
                    raise CutPower()

            attempt = SyntheticRun(root / "cut", on_event=interrupt)
            with self.assertRaises(CutPower):
                attempt.fit()
            attempt.store.backend.payload(attempt.store.source).write_bytes(b"truncated")
            resumed = SyntheticRun(root / "cut")
            resumed.fit(execution(mode="continue"), new=False)
            self.compare(reference, resumed)
            recovery = next(event for event in resumed.events if event["event"] == "resume")
            self.assertEqual((recovery["samples"], recovery["optimizer_step"], recovery["rollback"]), (4, 1, True))
            self.assertEqual(attempt.consumed[:4] + resumed.consumed, reference.consumed)
            self.assertTrue(any(event["event"] == "checkpoint_rejected" for event in resumed.events))

    def test_checkpoint_write_publication_and_rotation_faults(self):
        with TemporaryDirectory() as temporary:
            for stage in ("before", "write", "publish", "rotate"):
                with self.subTest(stage=stage):
                    directory = Path(temporary) / stage

                    def interrupt(fixture, event, fields):
                        if event != "checkpoint_start" or fields["samples"] != 4:
                            return
                        if stage == "before":
                            raise CutPower(stage)
                        if stage == "write":
                            def truncate(value, file):
                                file.write(b"partial")
                                raise CutPower(stage)
                            target, method, failure = torch, "save", truncate
                        else:
                            target, method = fixture.store.backend, stage

                            def failure(*args):
                                raise CutPower(stage)

                        mocked = patch.object(target, method, side_effect=failure)
                        mocked.start()
                        self.addCleanup(mocked.stop)
                        stop_patches.append(mocked)

                    stop_patches = []
                    attempt = SyntheticRun(directory, initial=1, on_event=interrupt)
                    with self.assertRaisesRegex(CutPower, stage):
                        attempt.fit()
                    for mocked in stop_patches:
                        mocked.stop()
                    resumed = SyntheticRun(directory, initial=1)
                    resumed.fit(execution(1, mode="continue"), new=False)
                    event = next(event for event in resumed.events if event["event"] == "resume")
                    self.assertEqual(event["samples"], 4 if stage == "rotate" else 0)

    def test_invalid_record_checksum_reference_and_config(self):
        with TemporaryDirectory() as temporary:
            for change in ("record_sha", "payload_sha", "reference"):
                with self.subTest(change=change):
                    root = Path(temporary) / change

                    def stop(fixture, event, fields):
                        if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 8:
                            raise CutPower()

                    attempt = SyntheticRun(root, initial=1, on_event=stop)
                    with self.assertRaises(CutPower):
                        attempt.fit()
                    for key in ("manifest", "runtime", "config"):
                        mismatched = checkpoints.Checkpoints(attempt.directory, {**attempt.identity, key: "different"},
                                                             attempt.emit)
                        with self.assertRaises(ValueError):
                            mismatched.open(new=False)
                    path = attempt.directory / f"commit-{attempt.store.sequence % 2}.json"
                    record = json.loads(path.read_text(encoding="utf-8"))
                    record.pop("record_sha256")
                    if change != "record_sha":
                        key = "sha256" if change == "payload_sha" else "id"
                        record["refs"]["latest_step.pt"][key] = None if key == "sha256" else "../unknown"
                        record["record_sha256"] = protocol.fingerprint(record)
                    training.write_json(path, record)
                    restored = SyntheticRun(root, initial=1)
                    restored.fit(execution(1, mode="continue"), new=False)
                    resume = next(event for event in restored.events if event["event"] == "resume")
                    self.assertEqual(resume["samples"], 4)
                    self.assertTrue(any(event["event"] == "commit_rejected" for event in restored.events))

    def test_invalid_schema_and_lineage_fall_back_even_with_verified_bytes(self):
        with TemporaryDirectory() as temporary:
            for key, replacement in (("schema", 1), ("parent", {"id": "invalid", "sequence": 1})):
                with self.subTest(key=key):
                    root = Path(temporary) / key

                    def stop(fixture, event, fields):
                        if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 8:
                            raise CutPower()

                    attempt = SyntheticRun(root, initial=1, on_event=stop)
                    with self.assertRaises(CutPower):
                        attempt.fit()
                    state = attempt.snapshot()
                    state[key] = replacement
                    payload = attempt.store.backend.payload(attempt.store.source)
                    torch.save(state, payload)
                    record_path = attempt.directory / f"commit-{attempt.store.sequence % 2}.json"
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                    record.pop("record_sha256")
                    record["refs"]["latest_step.pt"].update(bytes=payload.stat().st_size,
                                                            sha256=training.manifest_digest(payload))
                    training.write_json(record_path, record | {"record_sha256": protocol.fingerprint(record)})
                    resumed = SyntheticRun(root, initial=1)
                    resumed.fit(execution(1, mode="continue"), new=False)
                    recovered = next(item for item in resumed.events if item["event"] == "resume")
                    self.assertEqual(recovered["samples"], 4)

    def test_insufficient_disk_and_stale_unpublished_payload(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            stale = None
            real_persist = checkpoints.LocalGenerations.persist

            def failing_persist(backend, staged, reference):
                nonlocal stale
                if reference["sequence"] == 2:
                    stale = backend.directory / ".generation-crash.tmp"
                    stale.write_bytes(b"stale")
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real_persist(backend, staged, reference)

            attempt = SyntheticRun(root, initial=1)
            with patch.object(checkpoints.LocalGenerations, "persist", failing_persist):
                with self.assertRaisesRegex(OSError, "No space left on device"):
                    attempt.fit()
            self.assertTrue(stale.is_file())
            resumed = SyntheticRun(root, initial=1)
            resumed.fit(execution(1, mode="continue"), new=False)
            recovered = next(item for item in resumed.events if item["event"] == "resume")
            self.assertEqual(recovered["samples"], 0)
            self.assertFalse(stale.exists())

    def test_rotation_retains_bounded_referenced_generations(self):
        with TemporaryDirectory() as temporary:
            fixture = SyntheticRun(Path(temporary), size=33)
            fixture.fit()
            refs = {ref["id"] for record in fixture.store.read_records() for ref in record["refs"].values()}
            self.assertEqual(refs, {path.stem for path in fixture.store.backend.objects.glob("*.pt")})
            self.assertLessEqual(len(refs), 5)
            self.assertEqual(set(fixture.store.refs), checkpoints.ROLES)

    def test_validation_replay_and_completed_but_unfinalized(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = SyntheticRun(root / "reference", initial=1)
            reference.fit()
            for cut in ("validation", "before_commit", "after_commit"):
                with self.subTest(cut=cut):
                    def interrupt(fixture, event, fields):
                        if (cut == "validation" and event == "progress" and fields["phase"] == "validation"
                                or cut == "before_commit" and event == "checkpoint_start" and fields["phase"] == "epoch_complete"
                                or cut == "after_commit" and event == "checkpoint_verified" and fields["phase"] == "epoch_complete"):
                            raise CutPower(cut)
                    attempt = SyntheticRun(root / cut, initial=1, on_event=interrupt)
                    with self.assertRaisesRegex(CutPower, cut):
                        attempt.fit()
                    self.assertFalse((attempt.output / "history.json").exists())
                    resumed = SyntheticRun(root / cut, initial=1)
                    status = resumed.fit(execution(1, mode="continue"), new=False, finalize_only=cut == "after_commit")
                    self.assertEqual(status["completed_epoch"], 1)
                    self.assertEqual(resumed.consumed, [])
                    self.assertEqual(len([x for x in resumed.events if x["event"] == "validation_complete"]),
                                     int(cut != "after_commit"))
                    self.compare(reference, resumed)
                    self.assertEqual(len(json.loads((resumed.output / "history.json").read_text())), 1)

    def test_overflow_save_and_restore_skipped_update(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = SyntheticRun(root / "reference", initial=1, overflow_at=2)
            reference.fit()

            def stop(fixture, event, fields):
                if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 8:
                    raise CutPower()
            attempt = SyntheticRun(root / "cut", initial=1, overflow_at=2, on_event=stop)
            with self.assertRaises(CutPower):
                attempt.fit()
            saved = attempt.snapshot()
            self.assertEqual((saved["optimizer_attempts"], saved["global_optimizer_step"], saved["overflow_total"]),
                             (2, 1, 1))
            self.assertEqual(saved["scaler"]["scale"], 64.0)
            resumed = SyntheticRun(root / "cut", initial=1, overflow_at=2)
            resumed.fit(execution(1, mode="continue"), new=False)
            self.compare(reference, resumed)
            self.assertEqual(attempt.consumed + resumed.consumed, reference.consumed)

    def test_ownership_pause_and_durable_log_events(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            requested = iter([None, None, "budget reserve"])

            def pause_at_second_window():
                return next(requested, "budget reserve")

            fixture = SyntheticRun(root, initial=1, pause_request=pause_at_second_window)
            logger = full.json_logger("synthetic", "attempt-A", fixture.clock)
            path = root / "attempt.log"
            with path.open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
                fixture.on_event = lambda fixture, event, fields: logger(event, **fields)
                status = fixture.fit()
            self.assertEqual((status["reason"], status["samples"]), ("budget reserve", 4))
            self.assertEqual(fixture.snapshot()["cursor"]["samples"], 4)
            rows = [json.loads(line[5:]) for line in path.read_text(encoding="utf-8").splitlines()]
            verified = next(row for row in rows if row["event"] == "checkpoint_verified")
            self.assertGreater(verified["total_s"], 0)
            self.assertEqual(verified["attempt"], "attempt-A")
            resumed = SyntheticRun(root, initial=1)
            resumed.store.check_owner = lambda: (_ for _ in ()).throw(PermissionError("stale owner"))
            with self.assertRaisesRegex(PermissionError, "stale owner"):
                resumed.fit(execution(1, mode="continue"), new=False)
            self.assertEqual(resumed.consumed, [])

    def test_process_termination_after_verified_checkpoint(self):
        global SYNTHETIC_UPDATES
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
            exited = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--terminate", str(root)],
                                    env=env, capture_output=True, text=True, timeout=40)
            self.assertEqual(exited.returncode, 73, exited.stderr)
            resumed = SyntheticRun(root, initial=1)
            resumed.fit(execution(1, mode="continue"), new=False)
            event = next(row for row in resumed.events if row["event"] == "resume")
            self.assertEqual(event["optimizer_step"], 1)
            SYNTHETIC_UPDATES += event["optimizer_step"]
            self.assertEqual(resumed.snapshot()["global_optimizer_step"], 3)

    def test_all_three_notebook_kernels_on_cpu_synthetic_data(self):
        with TemporaryDirectory() as temporary:
            for slug in ("unet", "dnanet", "segformer"):
                with self.subTest(slug=slug):
                    fixture = SyntheticRun(Path(temporary) / slug, architecture=slug, initial=1, size=2)
                    self.assertEqual(sum(p.numel() for p in fixture.run.model.parameters()),
                                     protocol.POLICY["models"][slug]["parameters"])
                    result = fixture.fit()
                    self.assertEqual((result["global_optimizer_step"], result["completed_epoch"]), (1, 1))
                    self.assertEqual(len(fixture.snapshot()["history"][0]["points"]), 25)
                    ARCHITECTURE_CHECKPOINTS[slug] = [
                        {key: event[key] for key in ("phase", "bytes", "write_s", "verify_s", "persist_verify_s",
                                                     "publish_s", "total_s")}
                        for event in fixture.events if event["event"] == "checkpoint_verified"
                    ]

    def test_prefetch_replays_only_unconsumed_windows(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = SyntheticRun(root / "baseline", initial=1)
            baseline.fit()
            folder = root / "prefetched"
            folder.mkdir()

            def stop(fixture, event, fields):
                if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 4:
                    consumed = {item[0] for item in fixture.consumed}
                    deadline = time.monotonic() + 10
                    while not ({entry.name for entry in folder.iterdir()} - consumed):
                        if time.monotonic() > deadline:
                            raise AssertionError("The loader did not prefetch beyond the optimizer boundary.")
                        time.sleep(0.01)
                    raise CutPower()

            cut = SyntheticRun(root / "cut", workers=2, initial=1, on_event=stop)
            cut.run.data["train_sample"] = partial(recorded_frame, folder=folder)
            if sys.platform == "linux":
                with self.assertRaises(CutPower):
                    cut.fit()
                recovered = SyntheticRun(root / "cut", workers=2, initial=1)
                recovered.fit(execution(1, mode="continue"), new=False)
            else:
                # Spawn pickles the fixture sampler and collator. Production workers use fork.
                fixture_loader = torch.utils.data.DataLoader
                with patch.object(full, "DataLoader", side_effect=lambda *args, **kwargs: fixture_loader(
                    *args, **(kwargs | {"multiprocessing_context": "spawn", "collate_fn": spawn_collate})
                )):
                    with self.assertRaises(CutPower):
                        cut.fit()
                    recovered = SyntheticRun(root / "cut", workers=2, initial=1)
                    recovered.fit(execution(1, mode="continue"), new=False)
            self.compare(baseline, recovered)
            self.assertEqual(cut.consumed + recovered.consumed, baseline.consumed)

    @unittest.skipUnless(os.getenv("IRSTD_SYNTHETIC_CUDA") == "1" and torch.cuda.is_available(),
                         "CUDA FP16 integration check is opt-in")
    def test_bounded_cuda_amp_state_roundtrip(self):
        with TemporaryDirectory() as temporary:
            def stop(fixture, event, fields):
                if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 4:
                    raise CutPower()
            root = Path(temporary)
            fixture = SyntheticRun(root, initial=1, size=6, device="cuda:0", overflow_at=1, on_event=stop)
            with self.assertRaises(CutPower):
                fixture.fit()
            resumed = SyntheticRun(root, initial=1, size=6, device="cuda:0", overflow_at=1)
            result = resumed.fit(execution(1, mode="continue"), new=False)
            self.assertEqual((result["optimizer_attempts"], result["global_optimizer_step"]), (2, 1))
            saved = resumed.snapshot()
            self.assertTrue(saved["rng"]["torch_cuda"])
            self.assertEqual(saved["scaler"]["scale"], 64.0)


if __name__ == "__main__" and sys.argv[1:2] == ["--terminate"]:
    torch.set_num_threads(1)

    def terminate(fixture, event, fields):
        if event == "checkpoint_verified" and fixture.run.cursor["samples"] == 4:
            os._exit(73)

    SyntheticRun(Path(sys.argv[2]), initial=1, on_event=terminate).fit()
