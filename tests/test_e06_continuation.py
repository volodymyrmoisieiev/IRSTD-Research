"""Two-thread CPU checks for E06 recovery and the shared SegFormer evaluation path."""

import hashlib
import json
import random
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from test_e01_full_training import PROJECT, assert_equal, execution, frame

from e06_continuation import LINEAGE, RUN_ID, check_runtime, load_source, seed_recovery
from e01_colab_manual import MountedCheckpoints
from e01_full_checkpoints import Checkpoints
from e01_full_training import PauseAtBoundary, notebook_kernels
import e01_colab_data as cache_data
import e01_full_protocol as protocol
import training_state as training
from segformer_bn import BUFFERS, METHOD, TRAIN_IDS, evaluation_state, recalibrated_copy
from segformer_full_training import SegFormerFullRun


DEVICE = torch.device("cpu")
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)


class SmallSegFormer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.fusion = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.SyncBatchNorm(2))
        self.dropout = torch.nn.Dropout(0.9)
        self.head = torch.nn.Conv2d(2, 1, 1)

    def forward(self, image):
        return self.head(self.dropout(self.decoder.fusion(image)))


def stack(model, config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("learning_rate", 0.0003),
                                  betas=tuple(protocol.POLICY["optimizer"]["betas"]),
                                  eps=protocol.POLICY["optimizer"]["eps"], weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **protocol.POLICY["scheduler"])
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    return model, optimizer, schedule, scaler


def train_sample(index, flip):
    if flip:
        raise AssertionError("Recalibration passed a random flip.")
    # Exercise restoration of all three process RNGs, including work inside validation.
    random.random()
    np.random.random()
    torch.rand(1)
    return frame(index, False, side=32)


def kernels():
    return notebook_kernels(PROJECT / "notebooks/07_SegFormer.ipynb", "segformer")


class E06ContinuationTests(unittest.TestCase):
    def test_fixed_full_train_ids(self):
        roles, _ = cache_data.frozen_roles(PROJECT)
        ordered = sorted(roles["full_train"], key=lambda row: hashlib.sha256(
            f'2026:{row["original_split"]}:{row["image_id"]}'.encode()).hexdigest())
        self.assertEqual(tuple(row["image_id"] for row in ordered[24:32]), TRAIN_IDS)

    def test_reproducible_isolated_moments_and_rng(self):
        torch.manual_seed(2026)
        model, optimizer, schedule, scaler = stack(SmallSegFormer().train(), {})
        data = {"train_ids": TRAIN_IDS, "train_sample": train_sample}
        before = deepcopy(model.state_dict())
        controls = deepcopy([optimizer.state_dict(), schedule.state_dict(), scaler.state_dict()])
        rng = training.rng_state(cuda=False)
        with recalibrated_copy(model, data, DEVICE, lambda: None) as (first, moments, count):
            self.assertEqual(count, 8 * 32 * 32)
            self.assertTrue(all(not module.training for module in first.modules()))
            self.assertNotEqual(moments, {key: before[key].tolist() for key in BUFFERS})
            self.assertEqual(set(key for key, value in first.state_dict().items()
                                 if not torch.equal(before[key], value)), set(BUFFERS))
            torch.rand(2)
        assert_equal(rng, training.rng_state(cuda=False))
        assert_equal(before, model.state_dict())
        assert_equal(controls, [optimizer.state_dict(), schedule.state_dict(), scaler.state_dict()])
        self.assertTrue(model.training and model.dropout.training)
        with torch.no_grad():
            model.decoder.fusion[1].running_mean.fill_(500)
            model.decoder.fusion[1].running_var.fill_(300)
        with recalibrated_copy(model, data, DEVICE, lambda: None) as (_, repeated, _):
            self.assertEqual(moments, repeated)
        with torch.no_grad():
            model.decoder.fusion[0].weight.mul_(2)
        with recalibrated_copy(model, data, DEVICE, lambda: None) as (_, updated, _):
            self.assertNotEqual(moments, updated)
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            with recalibrated_copy(model, data, DEVICE, lambda: None):
                torch.rand(3)
                raise RuntimeError("fixture interruption")
        assert_equal(rng, training.rng_state(cuda=False))

    def test_verified_e06_seed_and_exact_epoch_two_entry(self):
        source = PROJECT / "outputs/colab_imports/IRSTD-Full/Supplementary/E06/runs" / RUN_ID
        saved = load_source(source)
        config = saved["identity"]["config"]
        definitions, model_name, _, fingerprints = kernels()
        self.assertEqual(fingerprints, {name: saved["identity"]["code"][name] for name in fingerprints})
        model, optimizer, scheduler, scaler = stack(definitions[model_name](**config["architecture"]), config)
        identity = saved["identity"] | {"recovery_parent": LINEAGE["source"]["parent"], "segformer_evaluation": METHOD}
        data = {"train_size": 27038}
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            checkpoint_dir = root / "checkpoint"
            checkpoint_dir.mkdir()
            reports = root / "reports"
            reports.mkdir()
            mounted = root / "mounted"
            store = MountedCheckpoints(checkpoint_dir, mounted, identity, lambda *args, **kwargs: None)
            store.open(new=True)
            reference = seed_recovery(store, scheduler, saved)
            self.assertEqual(reference["sequence"], 9)
            self.assertEqual(reference, store.refs["best.pt"])
            recovered = store.load(reference)
            assert_equal(recovered["parent"], LINEAGE["source"]["parent"])
            for key in ("model", "optimizer", "scaler", "rng", "plan", "cursor", "learning_rates",
                        "global_optimizer_step", "optimizer_attempts", "overflow_total"):
                assert_equal(recovered[key], saved[key])
            scheduler_before = saved["scheduler"]
            self.assertEqual(set(key for key in scheduler_before
                                 if scheduler_before[key] != recovered["scheduler"][key]), {"best", "last_epoch"})
            self.assertEqual(recovered["scheduler"]["best"], 0.8696622052262588)
            self.assertEqual(recovered["history"][0]["evaluation_origin"], LINEAGE["evaluation"]["id"])
            self.assertEqual(saved["history"][0]["val_loss"], 9.808421964105499)
            evaluated = evaluation_state(recovered)
            self.assertEqual(set(key for key in evaluated if not torch.equal(evaluated[key], saved["model"][key])),
                             set(BUFFERS))
            self.assertEqual(len(recovered["segformer_evaluation"]["sweep_all_tolerances"]), 75)
            replacement = root / "replacement"
            replacement.mkdir()
            store = MountedCheckpoints(replacement, mounted, identity, store.emit)
            trainer = SegFormerFullRun(model, optimizer, scheduler, scaler, DEVICE, config, definitions,
                                       data, store, reports, store.emit)
            trainer.loader = lambda *, optimize: None

            def stop_before_update(*args, **kwargs):
                self.assertEqual((trainer.state["epoch"], trainer.cursor["samples"]), (2, 0))
                assert_equal(trainer.model.state_dict(), saved["model"])
                assert_equal(trainer.optimizer.state_dict(), saved["optimizer"])
                assert_equal(trainer.scaler.state_dict(), saved["scaler"])
                assert_equal(trainer.scheduler.state_dict(), recovered["scheduler"])
                rng = saved["rng"] | {"torch_cuda": []}
                assert_equal(training.rng_state(cuda=False), rng)
                raise PauseAtBoundary("cpu_fixture")

            trainer.kernels["train_epoch"] = stop_before_update
            result = trainer.fit(execution(1, mode="continue", reviewed=[1], cap=5), new=False)
            self.assertEqual((result["completed_epoch"], result["epoch"], result["reason"]), (1, 2, "cpu_fixture"))
            self.assertEqual(result["best_evaluation"]["training_checkpoint"], reference)
            checkpoint_file = store.backend.payload(reference)
            with checkpoint_file.open("ab") as file:
                file.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                store.load(reference)
        self.assertEqual(load_source(source)["history"][0]["val_loss"], 9.808421964105499)

    def test_runtime_lock_accepts_json_equivalent_fingerprint(self):
        source = PROJECT / "outputs/colab_imports/IRSTD-Full/Supplementary/E06/runs" / RUN_ID
        historical = json.loads((source / "manual/generations/full_run.json").read_text())["identity"]["runtime"]
        live = historical | {"cuda_devices": [(name, tuple(capability))
                                               for name, capability in historical["cuda_devices"]]}
        with patch("e06_continuation.numerical_identity", return_value=live):
            self.assertEqual(check_runtime(source, DEVICE, {}), historical)
        with patch("e06_continuation.numerical_identity", return_value=live | {"opencv": "changed"}):
            with self.assertRaisesRegex(ValueError, "opencv"):
                check_runtime(source, DEVICE, {})

    def test_scoring_export_from_recalibrated_copy_and_post_train_retry(self):
        config = {"amp": False, "workers": 0, "pin_memory": False, "validation_amp": False,
                  "physical_batch_size": 1, "accumulation_steps": 4, "validation_batch_size": 1,
                  "seed": 2026, "selection": protocol.SELECTION, "pos_weight": 1000.0}
        definitions, _, _, _ = kernels()
        model, optimizer, scheduler, scaler = stack(SmallSegFormer(), config)
        # High logits produce one component in each synthetic frame and a feasible operating point.
        with torch.no_grad():
            model.head.weight.mul_(0.001)
            model.head.bias.fill_(7)
        data = {"train_size": 8, "train_ids": TRAIN_IDS, "train_sample": train_sample,
                "val_size": 1, "val_sample": frame}
        identity = {"config": config, "train_size": 8, "segformer_evaluation": METHOD}
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            output = root / "output"
            output.mkdir()
            journal = root / "checkpoints"
            journal.mkdir()
            store = Checkpoints(journal, identity, lambda *args, **kwargs: None)
            store.open(new=True)
            runner = SegFormerFullRun(model, optimizer, scheduler, scaler, DEVICE, config, definitions,
                                      data, store, output, store.emit)
            runner.state = {"completed_epoch": 0, "history": [], "progress": protocol.initial_progress(),
                            "global_optimizer_step": 0, "optimizer_attempts": 0, "overflow_total": 0, "reviews": {}}
            runner.start_epoch(1)
            runner.save()
            runner.state.update(phase="post_train", optimizer_attempts=2, global_optimizer_step=2)
            runner.cursor.update(samples=8, microbatches=8, groups=2, updates=2, pixels=8192,
                                 sums={"bce_loss": 8192., "dice_loss": 8.},
                                 class_totals=[1., 1., 1., 1.])
            trained = runner.save()
            rng = training.rng_state(cuda=False)
            with patch.object(runner, "pause_request", return_value="validation_pause"):
                with self.assertRaises(PauseAtBoundary):
                    runner.finalize_epoch()
            self.assertEqual(store.source, trained)
            self.assertEqual(scheduler.last_epoch, 0)
            runner.finalize_epoch()
            self.assertEqual(scheduler.last_epoch, 1)
            assert_equal(rng, training.rng_state(cuda=False))
            report = json.loads((output / "evaluation-epoch-01.json").read_text())
            self.assertEqual(report["frames"], 1)
            self.assertEqual(len(report["points"]), 25)
            self.assertEqual(set(report["operating_points"]), {"0.01", "0.10", "0.50", "1.00"})
            points = report["evaluation_state"]["sweep_all_tolerances"]
            self.assertEqual({record["tolerance_px"] for record in points}, {1, 3, 5})
            self.assertEqual(len(points), 75)
            self.assertEqual(report["training_checkpoint"], store.source)
            self.assertEqual(report["evaluation_state"], store.load(store.source)["segformer_evaluation"])
            best = json.loads((output / "best_evaluation.json").read_text())
            self.assertEqual(best["buffers_sha256"], report["evaluation_state"]["buffers_sha256"])
            self.assertEqual(best["training_checkpoint"], store.source)


if __name__ == "__main__":
    unittest.main()
