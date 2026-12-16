"""Inference-only diagnostics using synthetic images and hand-set checkpoint tensors."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "notebooks/10_Training_Diagnostics.ipynb"
CELLS = {cell["id"]: "".join(cell["source"]) for cell in
         json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"}


def run_cells(namespace, ids=CELLS):
    for cell_id in ids:
        exec(compile(CELLS[cell_id], f"{NOTEBOOK}:{cell_id}", "exec"), namespace)


class DiagnosticsChecks(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dataset = self.root / "dataset"
        self.manifest = self.root / "manifest.csv"
        self.checkpoints = self.root / "checkpoints"
        self.checkpoints.mkdir()
        self.output = self.root / "diagnostics"
        self.settings = {"run_id": "synthetic-overfit", "model_variant": None,
                         "checkpoint_dir": str(self.checkpoints), "output_dir": str(self.output),
                         "device": os.getenv("IRSTD_DIAGNOSTIC_TEST_DEVICE", "cpu"), "cpu_threads": 2,
                         "fine_grid": True}
        environment = patch.dict(os.environ, {
            "IRSTD_PROJECT_ROOT": str(PROJECT),
            "IRSTD_DATASET_ROOT": str(self.dataset),
            "IRSTD_MANIFEST": str(self.manifest),
            "MPLBACKEND": "Agg",
        })
        environment.start()
        self.addCleanup(environment.stop)
        self.context = {}
        run_cells(self.context, ("imports", "source-context", "checkpoint-verification"))
        self.training = self.context["training"]

    def fixture(self):
        rows = []
        for i, shape in enumerate(((33, 47), (35, 41))):
            image_id = f"{i:08d}"
            image = (np.arange(np.prod(shape)) % 256).astype(np.uint8).reshape(shape)
            mask = np.zeros(shape, dtype=np.uint8)
            mask[shape[0] // 2, shape[1] // 2] = 255
            if i == 1:
                mask[1, 1] = 255
            paths = {}
            for column, folder, array in (("image_path", "images", image), ("mask_path", "masks", mask)):
                relative = Path(folder, "train", f"{image_id}.png")
                path = self.dataset / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
                paths[column] = (Path("data/raw/IRDST/IRDST_real") / relative).as_posix()
            pixel_hash = hashlib.sha256(json.dumps([image.dtype.str, shape]).encode("ascii") + b"\0")
            pixel_hash.update(image.data)
            rows.append({"image_id": image_id, "original_split": "train", "development_split": "train",
                         "exclusion_reason": "", "dataset_source": "IRDST-real", "segmentation_eligible": True,
                         "segmentation_annotation_source": "binary_mask_gt_zero", **paths,
                         "image_height": shape[0], "image_width": shape[1], "image_dtype": "uint8",
                         "mask_values": "0;255", "pixel_sha256": pixel_hash.hexdigest(),
                         "mask_foreground_pixels": int(np.count_nonzero(mask))})
        pd.DataFrame(rows).to_csv(self.manifest, index=False)
        training = self.training
        config = {"model": "dnanet", "model_variant": "synthetic", "experiment": "E01", "run_id": "synthetic-overfit",
                  "stage": "Overfit", "evaluation_split": "Train", "sampling_version": 1, "augmentation": False,
                  "largest_frames": False, "checkpoint_threshold": 0.5, "tolerance_px": 3, "seed": 2026,
                  "preprocessing": {"input": "IR", "normalization": "I/255", "original_resolution": True,
                                    "pad_multiple": 32, "flip_probability": 0.5},
                  "architecture": {"in_channels": 1, "out_channels": 1, "deep_supervision": True,
                                   "channels": [4, 8, 16, 32, 64], "blocks": [1, 1, 1, 1]},
                  "physical_batch_size": 1, "train_size": 2, "validation_size": 2, "amp": True,
                  "supervision_weights": [0.25] * 4}
        sampling = {"train_indices": [0, 1], "scoring_indices": [0, 1], "scoring_split": "Train",
                    "seed": 2026, "scheme": 1}
        manifest_hash = training.manifest_digest(self.manifest)
        self.metadata = self.root / "receipts/run_metadata.json"
        self.metadata.parent.mkdir()
        identity = {"config": config, "manifest_sha256": manifest_hash}
        training.write_json(self.metadata, {**identity, "sampling": sampling})
        training.write_json(self.checkpoints / "run.json", identity)
        self.settings["run_metadata"] = str(self.metadata)
        ctx, model_name, _ = self.context["scoring_context"]("dnanet", PROJECT, self.dataset)
        model = ctx[model_name](**config["architecture"])
        history = [{"epoch": i, "learning_rate": 0.001, "next_learning_rate": 0.001,
                    "val_loss": 0.6, "val_object_f1": 0.0, "amp_overflows": 0}
                   for i in (1, 2)]
        for epoch, name, bias in ((1, "best", -0.2), (2, "last", 0.2)):
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.final_head.bias.fill_(bias)
            state = {**identity, "schema": training.SCHEMA, "model": model.state_dict(),
                     "completed_epoch": epoch, "global_optimizer_step": epoch, "history": history[:epoch],
                     "sampling": {**sampling, "completed_epoch": epoch}, "progress": {"best_epoch": 1},
                     "scheduler": {"last_epoch": epoch}, "scaler": {"scale": 128.0}, "runtime": {}}
            torch.save(state, self.checkpoints / f"{name}.pt")

    def execute_notebook(self, **overrides):
        namespace = {"DIAGNOSTIC_SETTINGS": {**self.settings, **overrides}}
        with patch("IPython.display.display"), patch("matplotlib.pyplot.show"), patch("builtins.print"):
            run_cells(namespace)
        return namespace

    def test_inference_reports_and_cache_replay(self):
        self.fixture()
        original_hashes = {path: self.training.manifest_digest(path) for path in self.checkpoints.iterdir()}
        result = self.execute_notebook()
        report = result["report_output"]
        fixed = pd.read_csv(report / "checkpoint_metrics_at_0_5.csv")
        fixed = fixed[fixed.tolerance_px == 3].set_index("checkpoint")
        self.assertEqual(fixed.loc["best", "predicted_positive_pixels"], 0)
        self.assertEqual(fixed.loc["last", "predicted_positive_pixels"], 33 * 47 + 35 * 41)
        self.assertEqual(fixed.loc["last", "tp"], 2)
        self.assertEqual(result["foreground_pixels"], 3)
        self.assertFalse(any(run["reused"] for run in result["prediction_runs"].values()))
        self.assertEqual({run["runtime"]["inference_device"] for run in result["prediction_runs"].values()},
                         {"cuda:0" if self.settings["device"] == "cuda" else "cpu"})
        for artifact in ("checkpoint_losses.json", "class_bce_contributions.csv", "environment_comparison.csv",
                         "parameter_change_summary.json", "threshold_sensitivity.png",
                         "example_00000000.png", "exploratory_probability_grid.csv", "conclusions_uk.md",
                         "last/pixel_confusion.png"):
            self.assertTrue((report / artifact).is_file(), artifact)
        self.assertTrue(np.allclose(result["loss_table"].fused_bce,
                                    result["contributions"].query("head == 'fused'")
                                    .groupby("checkpoint").contribution_to_global_bce.sum()))
        second = self.execute_notebook(checkpoints=("last",), fine_grid=False)
        self.assertTrue(second["prediction_runs"]["last"]["reused"])
        self.assertNotEqual(second["report_output"], report)
        self.assertFalse((second["report_output"] / "parameter_change_summary.json").is_file())
        self.assertEqual(original_hashes, {path: self.training.manifest_digest(path)
                                           for path in self.checkpoints.iterdir()})

    def test_rejects_manifest_and_sampling_mismatch(self):
        self.fixture()
        state = self.training.load_checkpoint(self.checkpoints / "best.pt")
        verify = self.context["verify_checkpoint"]
        with self.assertRaisesRegex(ValueError, "Original manifest required"):
            verify(state, {**self.settings, "model": "dnanet", "experiment": "E01"}, "changed")
        modified = {**state, "sampling": {**state["sampling"], "scoring_indices": [1, 0]}}
        with self.assertRaisesRegex(ValueError, "ordered Overfit subset"):
            verify(modified, {**self.settings, "model": "dnanet", "experiment": "E01"}, state["manifest_sha256"])

    def test_other_architectures_expose_the_inference_path(self):
        expected = {"unet": {"in_channels": 1, "out_channels": 1, "base_channels": 8, "groups": 8},
                    "segformer": {"in_channels": 1, "out_channels": 1, "decoder_dim": 32,
                                  "encoder_dropout": 0.0, "attention_dropout": 0.0,
                                  "drop_path_rate": 0.1, "decoder_dropout": 0.1}}
        torch.set_num_threads(2)
        for name, architecture in expected.items():
            with self.subTest(name=name), torch.inference_mode():
                ctx, class_name, _ = self.context["scoring_context"](name, PROJECT, self.dataset)
                model = ctx[class_name](**architecture).eval()
                inputs = torch.zeros(1, 1, 32, 32)
                self.assertEqual(model(inputs).shape, inputs.shape)

    def test_cuda_memory_failure_falls_back_to_cpu(self):
        if self.settings["device"] != "cuda":
            self.skipTest("Run with IRSTD_DIAGNOSTIC_TEST_DEVICE=cuda to exercise CUDA fallback.")
        self.fixture()
        run_cells(self.context, ("runtime-records", "predict-checkpoint", "cache-and-device"))
        _, _, digests = self.context["scoring_context"]("dnanet", PROJECT, self.dataset)
        request = {"settings": {**self.settings, "model": "dnanet", "precision": "match", "gpu_uuid": None},
                   "manifest": str(self.manifest), "manifest_hash": self.training.manifest_digest(self.manifest),
                   "source_hashes": digests, "assets": str(PROJECT), "dataset": str(self.dataset),
                   "output": str(self.output), "amp": True, "checkpoints": {"best": {}, "last": {}}}
        attempts = []

        def synthetic_predictions(request, device, cache, checkpoint, ctx, class_name, runtime, amp):
            attempts.append(device.type)
            if len(attempts) == 2 and device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("Synthetic memory pressure")
            return {"runtime": runtime, "reused": True}

        with patch.dict(self.context, {"materialize_predictions": synthetic_predictions}), patch("builtins.print"):
            result = self.context["run_worker"](request)
        self.assertEqual(attempts, ["cuda", "cuda", "cpu", "cpu"])
        self.assertTrue(all(run["runtime"]["inference_device"] == "cpu"
                            and "out of memory" in run["fallback_reason"] for run in result.values()))


if __name__ == "__main__":
    unittest.main()

