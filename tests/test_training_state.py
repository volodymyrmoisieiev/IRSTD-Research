"""Training-path fixtures. No fixture calls a real optimizer step."""

import math
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from test_model_reporting import load_notebook_metrics, reporting
import training_state as training


def settings(**changes):
    return {
        "model": "unet", "model_variant": "base_32", "experiment": "E01", "run_id": "fixture",
        "runtime": "local", "stage": "Implementation", "authorize_training": False,
        "full_authorization": None, "resume": "auto", "seed": 2026, "physical_batch_size": 1,
        "accumulation_steps": 2, "learning_rate": 0.001, "weight_decay": 0.0001,
        "max_epochs": None, "scheduler": {"factor": 0.5, "patience": 3, "min_lr": 1e-6},
        "amp": False, "amp_initial_scale": 128.0, "workers": 0, "pin_memory": False,
        "largest_frames": False, "colab_cu_per_hour": None, **changes,
    }


class ConfigurationChecks(unittest.TestCase):
    def test_diagnostic_acceptance_requires_same_threshold_and_stability(self):
        strong_objects = dict(threshold=0.5, object_f1=0.95, pd=0.95, fppi=0.05)
        weak_objects = dict(threshold=0.55, object_f1=0.8, pd=0.95, fppi=0.05)
        points = [{**strong_objects, "dice": 0.49}, {**weak_objects, "dice": 0.6}]
        self.assertFalse(training.diagnostic_acceptance(points, detector=False, stable=True)["diagnostic_target_met"])
        points[0]["dice"] = 0.50
        acceptance = training.diagnostic_acceptance(points, detector=False, stable=True)
        self.assertEqual(acceptance["passing_thresholds"], [0.5])
        self.assertFalse(acceptance["pilot_authorized"])
        self.assertFalse(training.diagnostic_acceptance(points, detector=False, stable=False)["diagnostic_target_met"])
        boxes = [{**strong_objects, "box_recall": 0.75, "ap50": 0.75}]
        self.assertTrue(training.diagnostic_acceptance(boxes, detector=True, stable=True)["diagnostic_target_met"])
        boxes[0]["ap50"] = 0.74
        self.assertFalse(training.diagnostic_acceptance(boxes, detector=True, stable=True)["diagnostic_target_met"])

    def test_stages_and_authorization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {"output_root": root / "output", "checkpoint_root": root / "checkpoints",
                     "drive_mount": root / "drive"}
            config, out, checkpoint = training.resolve_config(settings(), **paths)
            self.assertEqual((config["max_epochs"], out, checkpoint), (0, None, None))
            with self.assertRaises(PermissionError):
                training.resolve_config(settings(stage="Smoke"), **paths)
            with self.assertRaises(PermissionError):
                training.resolve_config(settings(stage="Full", authorize_training=True,
                                                 full_authorization="fixture"), **paths)
            configurations = {
                "Smoke": (4, 4, 1, "Validation"), "Overfit": (12, 12, 50, "Train"),
                "Pilot": (512, 128, 4, "Validation"),
            }
            for stage, expected in configurations.items():
                config, out, checkpoint = training.resolve_config(
                    settings(stage=stage, authorize_training=True, full_authorization="fixture"), **paths,
                )
                self.assertEqual(tuple(config[key] for key in ("train_size", "validation_size", "max_epochs",
                                                               "evaluation_split")), expected)
                self.assertEqual(config["effective_batch_size"], 2)
                suffix = Path("unet", stage.lower(), "E01", "fixture")
                self.assertEqual(out, root / "output" / suffix)
                self.assertEqual(checkpoint, root / "checkpoints" / suffix)
                self.assertFalse(out.exists())
            self.assertFalse(training.resolve_config(
                settings(stage="Overfit", authorize_training=True), **paths)[0]["augmentation"])
            for invalid in ({"accumulation_steps": 0}, {"run_id": ".."}, {"max_epochs": 1},
                            {"largest_frames": True}, {"scheduler": {"factor": 1, "patience": 0, "min_lr": 0}}):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    training.resolve_config(settings(stage="Pilot", authorize_training=True, **invalid), **paths)
            with self.assertRaises(FileNotFoundError):
                training.resolve_config(settings(stage="Smoke", runtime="colab", authorize_training=True), **paths)
            with patch.object(Path, "is_mount", return_value=True):
                (paths["drive_mount"] / "MyDrive").mkdir(parents=True)
                with self.assertRaises(ValueError):
                    training.resolve_config(settings(stage="Smoke", runtime="colab", authorize_training=True), **paths)

    def test_asset_paths_and_largest_samples(self):
        root = Path.cwd()
        dataset = root / "custom data"
        relative = "data/raw/IRDST/IRDST_real/images/train/00000000.png"
        for path in (relative, relative.replace("/", "\\")):
            self.assertEqual(training.asset_path(path, root, dataset),
                             dataset / "images" / "train" / "00000000.png")
        with self.assertRaises(ValueError):
            training.asset_path("../outside.png", root, dataset)
        with self.assertRaises(ValueError):
            training.asset_path("D:\\data\\frame.png", root, dataset)
        records = pd.DataFrame({"image_height": [64, 256, 64, 192, 16, 32],
                                "image_width": [32, 64, 300, 192, 32, 32]})
        first = training.sample_indices(records, 4, 2026, largest=True)
        self.assertEqual(first, training.sample_indices(records, 4, 2026, largest=True))
        self.assertEqual(first, sorted(set(first)))
        self.assertTrue({1, 2, 3} <= set(first))
        self.assertNotEqual(training.epoch_seed(2026, 4), training.epoch_seed(2026, 5))


class CheckpointChecks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = settings(stage="Smoke", authorize_training=True)
        self.config, self.output, self.checkpoint = training.resolve_config(
            self.config, output_root=self.root / "out", checkpoint_root=self.root / "checkpoint",
            drive_mount=self.root / "drive",
        )
        self.manifest = self.root / "manifest.csv"
        self.manifest.write_text("image_id\nfixture\n", encoding="utf-8")
        self.checksum = training.manifest_digest(self.manifest)

    def test_round_trip_best_history_rng_and_resume(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        optimizer.state[model.weight] = {
            "step": torch.tensor(4.0), "exp_avg": torch.full_like(model.weight, 0.25),
            "exp_avg_sq": torch.full_like(model.weight, 0.125),
        }
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=0)
        scaler = torch.amp.GradScaler("cpu", init_scale=128)
        progress = training.initial_progress()
        contract = reporting.history_schema("segmentation", ("bce_loss", "dice_loss"))
        history = []
        with training.run_lock(self.checkpoint):
            with self.assertRaises(FileNotFoundError):
                training.open_run(self.output, self.checkpoint, {**self.config, "resume": "required"}, self.checksum)
            self.assertIsNone(training.open_run(self.output, self.checkpoint, self.config, self.checksum))
            for epoch, score in enumerate((0.2, 0.2), 1):
                improved = training.record_score(progress, epoch, score, 10)
                scheduler.step(score)
                row = dict.fromkeys(contract["required"], 0.0)
                history.append({**row, "epoch": epoch, "val_object_f1": score, "evaluation_label": "Validation"})
                state = {"schema": training.SCHEMA, "completed_epoch": epoch, "global_optimizer_step": 4,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "config": self.config, "manifest_sha256": self.checksum, "progress": progress,
                         "history": history, "rng": training.rng_state(cuda=False),
                         "sampling": {"completed_epoch": epoch}, "native_yolo": None,
                         "runtime": {"system": "Windows", "torch_version": str(torch.__version__)}}
                training.save_epoch(self.checkpoint, state, improved)
            expected_draws = (random.random(), np.random.random(), torch.rand(3))
            last = training.open_run(self.output, self.checkpoint, self.config, self.checksum)
            self.assertEqual(last["completed_epoch"] + 1, 3)
            self.assertEqual(last["completed_epoch"], len(last["history"]))
            best = training.load_best(self.checkpoint, last, self.config, self.checksum)
            self.assertEqual((best["completed_epoch"], last["progress"]["best_epoch"]), (1, 1))
            restored = torch.nn.Linear(1, 1)
            restored.load_state_dict(last["model"])
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            restored_optimizer.load_state_dict(last["optimizer"])
            restored_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(restored_optimizer, mode="max")
            restored_scheduler.load_state_dict(last["scheduler"])
            restored_scaler = torch.amp.GradScaler("cpu")
            restored_scaler.load_state_dict(last["scaler"])
            self.assertTrue(torch.equal(restored.weight, model.weight))
            self.assertTrue(torch.equal(restored_optimizer.state[restored.weight]["exp_avg"],
                                        optimizer.state[model.weight]["exp_avg"]))
            self.assertEqual(restored_scheduler.state_dict(), scheduler.state_dict())
            self.assertEqual(restored_scaler.state_dict(), scaler.state_dict())
            training.restore_rng(last["rng"], same_cuda=False, cuda=False, fallback_seed=0)
            actual_draws = (random.random(), np.random.random(), torch.rand(3))
            self.assertEqual(actual_draws[:2], expected_draws[:2])
            torch.testing.assert_close(actual_draws[2], expected_draws[2])
            training.history_files(self.output, last["history"], contract, last["progress"])
            training.history_files(self.output, last["history"], contract, last["progress"])
            table, milestones = reporting.read_history(self.output)
            self.assertEqual(table.epoch.tolist(), [1, 2])
            self.assertEqual(milestones["best_checkpoint_epoch"], 1)
            with self.assertRaises(ValueError):
                training.history_files(self.output, last["history"] + [last["history"][-1]], contract, last["progress"])
            with self.assertRaises(ValueError):
                training.open_run(self.output, self.checkpoint, self.config, "changed manifest")
            with self.assertRaises(ValueError):
                training.open_run(self.output, self.checkpoint, {**self.config, "physical_batch_size": 2}, self.checksum)
            training.validate_checkpoint(last, {**self.config, "runtime": "colab", "workers": 2}, self.checksum)
            self.assertFalse(training.runtime_matches(last["runtime"], {**last["runtime"], "system": "Linux"}))
            other_output = self.root / "other_output"
            other_output.mkdir()
            (other_output / "history.csv").write_text("existing experiment", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                training.open_run(other_output, self.checkpoint, self.config, self.checksum)
            self.assertEqual((other_output / "history.csv").read_text(encoding="utf-8"), "existing experiment")
            training.write_json(self.checkpoint / "complete.json", {"fixture": True})
            with self.assertRaises(FileExistsError):
                training.open_run(self.output, self.checkpoint, self.config, self.checksum)

    def test_partial_write_and_best_recovery(self):
        self.checkpoint.mkdir(parents=True)
        progress = training.initial_progress()
        training.record_score(progress, 1, 0.5, 10)
        state = {"schema": training.SCHEMA, "completed_epoch": 1, "sampling": {"completed_epoch": 1},
                 "history": [{"epoch": 1}], "progress": progress, "manifest_sha256": self.checksum,
                 "config": self.config}
        training.save_epoch(self.checkpoint, state, True)
        last = self.checkpoint / "last.pt"
        best = self.checkpoint / "best.pt"
        best.rename(self.checkpoint / "best.pending.pt")
        self.assertEqual(training.load_best(self.checkpoint, training.load_checkpoint(last),
                                            self.config, self.checksum)["completed_epoch"], 1)
        self.assertTrue(best.is_file())

        def interrupted(path):
            path.write_bytes(b"partial archive")
            raise OSError("interrupted fixture")

        with patch.object(torch, "save", side_effect=lambda state, path: interrupted(path)):
            with self.assertRaises(OSError):
                training.save_epoch(self.checkpoint, state, True)
        self.assertEqual(training.load_checkpoint(last)["completed_epoch"], 1)
        self.assertTrue(best.exists())
        best.unlink()
        self.assertEqual(training.load_best(self.checkpoint, training.load_checkpoint(last),
                                            self.config, self.checksum)["completed_epoch"], 1)

    def test_strict_stop_and_zero_diagnostic_counter(self):
        progress = training.initial_progress()
        self.assertTrue(training.record_score(progress, 1, 0.0, 10))
        for epoch in range(2, 12):
            self.assertFalse(training.record_score(progress, epoch, 0.0, 10))
            self.assertEqual(progress["early_stopped"], epoch == 11)
            self.assertEqual(progress["zero_f1_epochs"], epoch)
        self.assertEqual(progress["best_epoch"], 1)
        with self.assertRaises(ValueError):
            training.record_score(progress, 12, float("nan"), 10)

    def test_controlled_overfit_continuation_preserves_identity_and_requires_phase_marker(self):
        def config(limit, **changes):
            return training.resolve_config(
                settings(stage="Overfit", authorize_training=True, amp=True, accumulation_steps=4,
                         optimizer_update_limit=limit, **changes),
                output_root=self.root / "out", checkpoint_root=self.root / "checkpoint",
                drive_mount=self.root / "drive",
            )

        first, output, checkpoint = config(75, pos_weight=1000)
        next_phase, _, _ = config(150, pos_weight=1000, resume="required")
        wrong_weight, _, _ = config(150, pos_weight=1, resume="required")
        self.assertEqual(training.portable_config(first), training.portable_config(next_phase))
        progress = training.initial_progress()
        for epoch in range(1, 26):
            training.record_score(progress, epoch, 0.0, None)
        self.assertFalse(progress["early_stopped"])
        state = {"schema": training.SCHEMA, "completed_epoch": 25, "sampling": {"completed_epoch": 25},
                 "history": [{"epoch": epoch} for epoch in range(1, 26)], "progress": progress,
                 "manifest_sha256": self.checksum, "config": first, "global_optimizer_step": 75}
        with training.run_lock(checkpoint):
            self.assertIsNone(training.open_run(output, checkpoint, first, self.checksum))
            training.save_epoch(checkpoint, state, True)
            with self.assertRaisesRegex(ValueError, "completed 75-update phase"):
                training.open_run(output, checkpoint, next_phase, self.checksum)
            training.write_json(training.completion_path(checkpoint / "complete.json", first),
                                {"global_optimizer_step": 75})
            restored = training.open_run(output, checkpoint, next_phase, self.checksum)
            self.assertEqual(restored["completed_epoch"], 25)
            with self.assertRaises(ValueError):
                training.open_run(output, checkpoint, wrong_weight, self.checksum)
            legacy = {key: value for key, value in self.config.items() if key != "pos_weight"}
            training.validate_checkpoint({"config": legacy, "manifest_sha256": self.checksum},
                                         self.config, self.checksum)
            with self.assertRaises(ValueError):
                training.validate_checkpoint({"config": legacy, "manifest_sha256": self.checksum},
                                             {**self.config, "pos_weight": 1000}, self.checksum)


class NotebookEpochChecks(unittest.TestCase):
    def test_weighted_bce_matches_unweighted_at_one_and_masks_padding(self):
        logits = torch.tensor([[[[0.4, -1.0, float("nan")]]]], requires_grad=True)
        target = torch.tensor([[[[0.0, 1.0, float("inf")]]]])
        valid = torch.tensor([[[[True, True, False]]]])
        for notebook in ("05_UNet.ipynb", "06_DNANet.ipynb", "07_SegFormer.ipynb"):
            with self.subTest(notebook=notebook):
                loss = load_notebook_metrics(notebook, ("segmentation_loss",), {
                    "torch": torch, "F": F, "DICE_EPSILON": 1e-6,
                })["segmentation_loss"]
                baseline = loss(logits, target, valid)
                torch.testing.assert_close(loss(logits, target, valid, pos_weight=1.0), baseline, rtol=0, atol=0)
                expected = F.binary_cross_entropy_with_logits(logits[valid], target[valid], reduction="none")
                weighted = loss(logits, target, valid, pos_weight=1000)
                torch.testing.assert_close(weighted["bce"], (expected[0] + expected[1] * 1000) / 2)
                torch.testing.assert_close(weighted["dice"], baseline["dice"], rtol=0, atol=0)
                grad = torch.autograd.grad(weighted["total"], logits)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertEqual(grad[~valid].item(), 0.0)
        diagnostic = training.summarize_class_bce(training.unweighted_bce_by_class(logits, target, valid))
        self.assertAlmostEqual(diagnostic["unweighted_foreground_bce"], expected[1].item())
        self.assertAlmostEqual(diagnostic["unweighted_background_bce"], expected[0].item())

    def test_dnanet_keeps_native_head_losses(self):
        names = ("segmentation_loss", "supervised_segmentation_loss", "final_logits")
        functions = load_notebook_metrics("06_DNANet.ipynb", names, {
            "torch": torch, "math": math, "F": F, "DICE_EPSILON": 1e-6,
            "SUPERVISION_WEIGHTS": (0.25,) * 4,
        })
        logits = tuple(torch.full((1, 1, 2, 3), float(i)) for i in range(4))
        target = torch.zeros_like(logits[0])
        target[..., 1, 1] = 1
        valid = torch.ones_like(target, dtype=torch.bool)
        native = functions[names[1]](logits, target, valid)
        logged = functions[names[1]](logits, target, valid, include_heads=True)
        for term in ("bce", "dice", "total"):
            torch.testing.assert_close(logged[term], native[term])
            for head, values in zip(("aux1", "aux2", "aux3", "fused"), logits):
                torch.testing.assert_close(logged[f"{head}_{term}"], functions[names[0]](values, target, valid)[term])
        weighted = functions[names[1]](logits, target, valid, include_heads=True, pos_weight=1000)
        for head, values in zip(("aux1", "aux2", "aux3", "fused"), logits):
            expected = functions[names[0]](values, target, valid, pos_weight=1000)
            torch.testing.assert_close(weighted[f"{head}_bce"], expected["bce"])
        self.assertIs(functions[names[2]](logits), logits[-1])

    def test_yolo_native_branch_capture_calls_each_loss_once(self):
        output = {}
        component_names = ("box_loss", "cls_loss", "l1_loss")

        def make_branch(multiplier):
            def loss(predictions, batch):
                values = predictions * multiplier
                return values * len(batch["img"]), dict(zip(component_names, values.detach()))
            return Mock(loss=Mock(side_effect=loss))

        class NativeCriterion:
            def __init__(self):
                self.one2many = make_branch(1)
                self.one2one = make_branch(2)
                self.o2m, self.o2o = 0.8, 0.2

            def __call__(self, raw, batch):
                many, _ = self.one2many.loss(raw["one2many"], batch)
                one, items = self.one2one.loss(raw["one2one"], batch)
                return self.o2m * many + self.o2o * one, items

        original = NativeCriterion()
        output["one2many"], output["one2one"] = original.one2many.loss, original.one2one.loss
        names = ("training_criterion", "detector_training_terms")
        functions = load_notebook_metrics("08_YOLO.ipynb", names, {
            "detection_criterion": lambda model: original,
            "detection_loss": lambda criterion, predictions, batch: criterion(predictions, batch),
        })
        native, captured = functions[names[0]](None)
        many = torch.tensor([1., 2., 3.], requires_grad=True)
        one = torch.tensor([4., 5., 6.], requires_grad=True)
        loss, terms = functions[names[1]](native, captured, {"one2many": many, "one2one": one},
                                          {"img": torch.zeros(2, 1, 2, 2)})
        self.assertIs(original, native)
        for branch in output.values():
            branch.assert_called_once()
        self.assertAlmostEqual(terms["one2many_l1_loss"].item(), 3)
        self.assertAlmostEqual(terms["one2one_l1_loss"].item(), 12)
        self.assertAlmostEqual(terms["loss"].item(), sum(terms[key].item() for key in component_names), places=5)
        gradient_many, gradient_one = torch.autograd.grad(loss / 2, (many, one))
        torch.testing.assert_close(gradient_many, torch.full((3,), 0.8))
        torch.testing.assert_close(gradient_one, torch.full((3,), 0.4))

    def test_segmentation_window_uses_separate_denominators_and_short_window(self):
        names = ("segmentation_loss", "segmentation_training_terms", "update_segmentation_totals",
                 "mean_segmentation_losses", "train_epoch")
        gradients = []
        dispatch = Mock(side_effect=lambda model, *_: gradients.append(model.weight.grad.detach().clone()) or True)
        functions = load_notebook_metrics("05_UNet.ipynb", names, {
            "torch": torch, "F": F, "DICE_EPSILON": 1e-6, "math": math, "training": training,
            "tqdm": lambda iterator, **kwargs: iterator, "apply_accumulated_gradients": dispatch,
        })
        model = torch.nn.Conv2d(1, 1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.25)
        optimizer = Mock()
        optimizer.zero_grad.side_effect = lambda **_: model.zero_grad(set_to_none=True)
        scaler = Mock()
        scaler.scale.side_effect = lambda loss: loss

        def batch(width, count, images):
            shape = (images, 1, 1, width)
            values = torch.linspace(-2, 2, math.prod(shape)).reshape(shape)
            mask = torch.arange(width).expand(shape) < count
            target = values > 0
            return {"image": values, "valid_mask": mask, "target": target,
                    "metadata": [{"original_shape": (1, width)} for _ in range(images)]}

        batches = [batch(3, 3, 2), batch(4, 2, 1), batch(5, 4, 1)]
        recorded, profile, updates, overflows = functions["train_epoch"](
            model, batches, optimizer, scaler, torch.device("cpu"), settings(pos_weight=1000),
        )
        self.assertEqual((updates, overflows, profile["train_images"]), (2, 0, 4))
        optimizer.step.assert_not_called()
        for observed, window in zip(gradients, (batches[:2], batches[2:])):
            columns = [torch.cat([F.pad(b[key], (0, 5 - b[key].shape[-1])) for b in window])
                       for key in ("image", "target", "valid_mask")]
            expected_loss = functions["segmentation_loss"](model(columns[0]), *columns[1:], pos_weight=1000)["total"]
            expected = torch.autograd.grad(expected_loss, model.weight)[0]
            torch.testing.assert_close(observed, expected)
        columns = [torch.cat([F.pad(b[key], (0, 5 - b[key].shape[-1])) for b in batches])
                   for key in ("image", "target", "valid_mask")]
        torch.testing.assert_close(torch.tensor(recorded["loss"]),
                                   functions["segmentation_loss"](model(columns[0]), *columns[1:],
                                                                   pos_weight=1000)["total"])

    def test_gradient_overflow_dispatch_uses_no_optimizer_step(self):
        names = ("apply_accumulated_gradients",)
        functions = load_notebook_metrics("08_YOLO.ipynb", names, {"torch": torch})
        apply = functions[names[0]]
        model = torch.nn.Linear(1, 1)
        optimizer, scaler = Mock(), Mock()
        model.weight.grad = torch.full_like(model.weight, float("inf"))
        scaler.is_enabled.return_value = True
        self.assertFalse(apply(model, optimizer, scaler))
        scaler.update.assert_called_once()
        scaler.step.assert_not_called()
        optimizer.step.assert_not_called()
        scaler.is_enabled.return_value = False
        with self.assertRaises(FloatingPointError):
            apply(model, optimizer, scaler)


if __name__ == "__main__":
    unittest.main()
