"""Synthetic implementation tests. All generated files use temporary directories."""

import ast
import json
import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import matplotlib
import numpy as np
import pandas as pd


matplotlib.use("Agg")
NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
import model_reporting as reporting


def load_notebook_metrics(notebook, names, namespace):
    cells = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))["cells"]
    definitions = []
    for cell in cells:
        if cell["cell_type"] == "code":
            definitions.extend(node for node in ast.parse("".join(cell["source"])).body
                               if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
    if {node.name for node in definitions} != set(names):
        raise AssertionError(f"Missing expected metric definitions in {notebook}")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), notebook, "exec"), namespace)
    return namespace


def segmentation_fixture():
    probability = np.full((9, 12), np.nan, dtype=np.float32)
    probability[:8, :10] = 0.03
    probability[1, 1] = 0.95
    probability[5, 9] = 0.70
    target = np.zeros(probability.shape, dtype=bool)
    target[1, 1] = target[5, 5] = target[-1, -1] = True
    valid = np.zeros_like(target)
    valid[:8, :10] = True
    valid[0, 0] = False
    target[0, 0] = True
    probability[0, 0] = np.nan
    return {"image_id": "00000001", "original_shape": (8, 10), "probability": probability,
            "target": target, "valid_mask": valid}


def box_fixture(centers, scores=None):
    centers = np.array(centers, dtype=np.float32).reshape(-1, 2)
    data = {"centers": centers, "boxes": np.column_stack((centers - 0.5, centers + 0.5)),
            "areas": np.ones(len(centers), dtype=int)}
    if scores is not None:
        data["scores"] = np.array(scores, dtype=np.float32)
    return data


class ReportingChecks(unittest.TestCase):
    def test_pilot_threshold_diagnostics_and_measured_caps(self):
        results = {
            0.2: {"object": {3: {"object_f1": 0.7, "pd": 0.8, "fppi": 0.5}}, "pixel": {"dice": 0.25}},
            0.5: {"object": {3: {"object_f1": 0.1, "pd": 0.1, "fppi": 0.0}}, "pixel": {"dice": 0.05}},
            0.7: {"object": {3: {"object_f1": 0.6, "pd": 0.7, "fppi": 0.1}}, "pixel": {"dice": 0.2}},
        }
        summary = reporting.pilot_sweep_summary(results, 0.5)
        self.assertAlmostEqual(summary["grid_f1_gain"], 0.6)
        self.assertEqual((summary["grid_threshold"], summary["grid_pixel_f1"]), (0.2, 0.25))
        self.assertEqual([summary[f"pd_at_fppi_le_{limit}"] for limit in ("0_0", "0_1", "0_5", "1_0")],
                         [0.1, 0.7, 0.8, 0.8])

    @classmethod
    def setUpClass(cls):
        base = {"np": np, "cv2": cv2, "math": math, "torch": None,
                "Fraction": Fraction, "PROBABILITY_THRESHOLD": 0.5, "OPERATING_THRESHOLD": 0.5,
                "PRIMARY_TOLERANCE": 3, "LOCALIZATION_TOLERANCES": (1, 3, 5),
                "FROC_THRESHOLDS": (0.5, 0.75, 0.95), "BOX_IOU_THRESHOLDS": tuple(range(50, 100, 5))}
        base["BOX_IOU_THRESHOLDS"] = tuple(value / 100 for value in base["BOX_IOU_THRESHOLDS"])
        cls.segmentation = {
            name: load_notebook_metrics(name, {"SegmentationMetrics", "metric_results", "component_objects",
                                              "as_numpy", "match_objects", "safe_ratio"}, dict(base))
            for name in ("05_UNet.ipynb", "06_DNANet.ipynb", "07_SegFormer.ipynb")
        }
        common = cls.segmentation["05_UNet.ipynb"]
        cls.detection = load_notebook_metrics("08_YOLO.ipynb", {"box_iou", "box_pr_curve", "box_metrics",
                                                              "object_metrics", "froc_points",
                                                              "diagnostic_detector_points",
                                                              "box_localization_diagnostics"},
                                             {**base, **{name: common[name] for name in ("match_objects", "safe_ratio")}})

    def test_overfit_box_thresholds_and_localization(self):
        prediction = box_fixture([(2, 2), (6, 5), (20, 20)], [0.85, 0.6, 0.52])
        target = box_fixture([(2, 2), (5, 5)])
        points = self.detection["diagnostic_detector_points"]([prediction], [target])
        self.assertEqual([(p["tp"], p["fp"], p["box_recall"]) for p in points],
                         [(2, 1, 0.5), (1, 0, 0.5), (0, 0, 0)])
        self.assertEqual([p["ap50"] for p in points], [51 / 101] * 3)
        rows = self.detection["box_localization_diagnostics"]([prediction], [target], ["fixture"], [0.5, 0.75])
        self.assertEqual(rows[0]["iou"], 1)
        self.assertEqual(rows[1]["center_error_px"], 1)
        self.assertEqual(rows[1]["iou"], 0)
        self.assertFalse(rows[-1]["matched"])

    def test_streaming_padding_confusion_and_architecture_consistency(self):
        frame = segmentation_fixture()
        for name, metrics in self.segmentation.items():
            with self.subTest(notebook=name):
                points, results, pr = reporting.segmentation_sweep(
                    [frame], (0.5, 0.75, 0.95), (1, 3, 5), metrics["SegmentationMetrics"], metrics["metric_results"],
                )
                accumulator = results["accumulator"]
                self.assertEqual(accumulator.valid_pixels, 79)
                report, matrix, normalized = reporting.pixel_confusion_report(accumulator.pixel[0.5], 79)
                np.testing.assert_array_equal(matrix, [[76, 1], [1, 1]])
                np.testing.assert_allclose(normalized.sum(axis=1), [1, 1])
                self.assertEqual(report.support.tolist(), [77, 2, 79, 79])
                self.assertAlmostEqual(report.loc[1, "f1_score"], 0.5)
                self.assertAlmostEqual(report.loc[2, "precision"], (76 / 77 + 0.5) / 2)
                self.assertAlmostEqual(report.loc[3, "recall"], 77 / 79)
                self.assertAlmostEqual(results["scores"][0.5]["pixel"]["pixel_fa"], 1 / 79)
                summary = reporting.detection_report(points, 0.5)
                self.assertEqual(summary.tp.tolist(), [1, 1, 2])
                self.assertEqual(summary.fp.tolist(), [1, 1, 0])
                self.assertEqual(summary.fn.tolist(), [1, 1, 0])
                self.assertEqual(summary.ground_truth_objects.tolist(), [2, 2, 2])
                self.assertEqual(summary.predicted_objects.tolist(), [2, 2, 2])
                self.assertAlmostEqual(summary.iloc[2].mean_localization_error_px, 2.0)
                self.assertEqual((int(pr.foreground.sum()), int(pr.background.sum())), (2, 77))
                self.assertAlmostEqual(pr.curve()[1], 0.5 + (0.5 + 2 / 79) / 4)

    def test_original_coordinates_and_detection_agreement(self):
        frame = segmentation_fixture()
        flipped = {**frame, "flipped": True}
        for name in ("probability", "target", "valid_mask"):
            flipped[name] = frame[name].copy()
            flipped[name][:8, :10] = frame[name][:8, :10][:, ::-1]
        metrics = self.segmentation["05_UNet.ipynb"]
        pred, gt = reporting.segmentation_detections(flipped, 0.5, metrics["component_objects"])
        np.testing.assert_array_equal(gt["centers"], [[1, 1], [5, 5]])
        np.testing.assert_array_equal(gt["areas"], [1, 1])
        np.testing.assert_array_equal(pred["centers"], [[1, 1], [9, 5]])
        prediction = box_fixture(pred["centers"], pred["scores"])
        target = box_fixture(gt["centers"])
        boxes = self.detection["box_metrics"]([prediction], [target], 0.5)
        self.assertEqual((boxes["box_tp"], boxes["box_fp"], boxes["box_fn"]), (1, 1, 1))
        self.assertAlmostEqual(boxes["ap50"], 51 / 101)
        self.assertAlmostEqual(boxes["ap50_95"], 51 / 101)
        points = pd.DataFrame(self.detection["froc_points"]([prediction], [target]))
        summary = reporting.detection_report(points, 0.5)
        self.assertEqual(summary.tp.tolist(), [1, 1, 2])

    def test_missing_history_empty_and_zero_denominators(self):
        self.assertEqual(reporting.read_history(None), (None, {}))
        self.assertFalse(reporting.plot_history(pd.DataFrame(), {}, "segmentation", ()))
        with TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "history.csv").touch()
            self.assertEqual(reporting.read_history(output), (None, {}))
            reporting.publish_table(pd.DataFrame(), output, "empty")
            self.assertFalse((output / "empty.csv").exists())
        report, _, normalized = reporting.pixel_confusion_report((0, 0, 0), 0)
        self.assertTrue((report.iloc[:, 1:] == 0).all().all())
        self.assertFalse(normalized.any())
        self.assertEqual(reporting.PixelPR().curve()[1], None)
        metrics = self.segmentation["05_UNet.ipynb"]
        points, results, _ = reporting.segmentation_sweep([], (0.5,), (3,), metrics["SegmentationMetrics"],
                                                          metrics["metric_results"])
        self.assertTrue(points.empty)
        self.assertEqual(results, {})
        box_metrics = self.detection["box_metrics"]
        self.assertIsNone(box_metrics([box_fixture([], [])], [box_fixture([])])["ap50"])
        self.assertEqual(box_metrics([box_fixture([], [])], [box_fixture([(2, 2)])])["ap50"], 0.0)

    def test_validation_selection_and_train_only_bins(self):
        points = pd.DataFrame({"threshold": [0.3, 0.4, 0.5, 0.6], "tolerance_px": [3, 3, 3, 5],
                               "object_f1": [0.8, 0.8, 0.8, 1], "fppi": [1, 0, 0, 0]})
        frozen = reporting.operating_threshold("Validation", "verified-fixture", points)
        self.assertEqual(frozen["threshold"], 0.4)
        with self.assertRaises(ValueError):
            reporting.operating_threshold("Official Test", "verified-fixture", points)
        with self.assertRaises(ValueError):
            reporting.operating_threshold("Clean Test", "different-fixture", points, frozen)
        with self.assertRaises(ValueError):
            list(reporting.checked_frames([{"image_id": "b"}, {"image_id": "a"}], ["a", "b"], manifest_order=True))
        with self.assertRaises(ValueError):
            list(reporting.checked_frames([{"image_id": "b"}], ["a"]))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "targets.csv"
            pd.DataFrame({"stem": ["01", "02", "03", "04"], "split": ["train", "train", "train", "test"],
                          "component": 1, "scr": [1., 3., 100., 1000.],
                          "local_contrast": [0.1, 0.3, 0.6, 0.9]}).to_csv(path, index=False)
            _, bins, provenance = reporting.eda_target_context(path, ["01", "02", "04"])
            self.assertEqual(provenance["scr"]["train_targets"], 2)
            self.assertEqual(bins["scr"], [1.5, 2.0, 2.5])

    @patch.object(reporting.plt, "show")
    @patch.object(reporting, "display")
    def test_figures_and_artifact_export(self, display, show):
        metrics = self.segmentation["05_UNet.ipynb"]
        frame = segmentation_fixture()
        points, results, pr = reporting.segmentation_sweep([frame], (0.5, 0.75), (1, 3, 5),
                                                          metrics["SegmentationMetrics"], metrics["metric_results"])
        accumulator = results["accumulator"]
        prediction, target = reporting.segmentation_detections(frame, 0.5, metrics["component_objects"])
        analysis = reporting.DetectionAnalysis(metrics["match_objects"])
        analysis.update("00000001", prediction, target)
        box_prediction = box_fixture(prediction["centers"], prediction["scores"])
        box_target = box_fixture(target["centers"])
        box_analysis = reporting.DetectionAnalysis(metrics["match_objects"])
        box_analysis.update("00000002", box_prediction, box_target)
        box_analysis.update("00000003", box_fixture([(1, 1), (5, 5)], [0.9, 0.8]), box_target)
        box_analysis.update("00000001", box_fixture([(1, 1), (5, 5)], [0.9, 0.8]), box_target)
        self.assertEqual(box_analysis.examples["successful"]["image_id"], "00000001")
        image = np.arange(80, dtype=np.uint8).reshape(8, 10)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            validation, frozen, scope = reporting.evaluation_scope(output, "Validation", "fixture", (0.5, 0.75), (1, 3, 5))
            threshold = reporting.publish_object_evaluation(points, scope, frozen, "Synthetic fixture", validation)
            _, frozen, _ = reporting.evaluation_scope(output, "Official Test", "fixture", (0.5, 0.75), (1, 3, 5))
            self.assertEqual(frozen["threshold"], threshold)
            self.assertFalse((output / "official_test").exists())
            reporting.publish_pixel_report(accumulator.pixel[0.5], 79, "Synthetic fixture", validation)
            reporting.publish_pixel_pr(pr, "Synthetic fixture", validation)
            reporting.publish_research_analysis(analysis, {}, {}, "Synthetic fixture", validation)
            reporting.publish_examples(analysis, lambda _: image, 0.5, "Synthetic fixture", validation, kind="segmentation")
            reporting.publish_examples(box_analysis, lambda _: image, 0.5, "Synthetic fixture", output, kind="detection")
            reporting.publish_box_report(self.detection["box_metrics"]([box_prediction], [box_target]),
                                         {"score_floor": 0.001, "max_detections": 300}, "Synthetic fixture", output)
            self.assertNotEqual(reporting.run_directory(output, "Y01", "fixture"),
                                reporting.run_directory(output, "Y02", "fixture"))
            for kind, components in (("segmentation", ("bce_loss", "dice_loss")),
                                     ("detection", ("box_loss", "cls_loss", "l1_loss"))):
                history = pd.DataFrame({name: [0.5, 0.4] for name in reporting.history_schema(kind, components)["required"]})
                history["epoch"] = [1, 2]
                self.assertTrue(reporting.plot_history(history, {"best_checkpoint_epoch": 1, "early_stopping_epoch": 2},
                                                       kind, components, output=output))
            for path in (validation / "object_pr_froc.png", validation / "pixel_confusion.png", validation / "pixel_pr.png",
                         validation / "target_subgroup_pd.png", validation / "localization_error.png",
                         validation / "false_positive_analysis.png", validation / "example_missed_target.png",
                         output / "example_false_positive.png", output / "box_pr.png",
                         output / "learning_segmentation.png", output / "learning_detection.png"):
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", str(path))
            pixel_json = json.loads((validation / "pixel_classification.json").read_text())
            self.assertEqual(pixel_json[1]["class"], "Foreground")
            self.assertEqual(pd.read_csv(validation / "pixel_classification.csv").loc[1, "support"], 2)
            target_table = pd.read_csv(validation / "target_subgroups.csv")
            self.assertEqual(int(target_table.loc[target_table.group == "1 px", "ground_truth_objects"].iloc[0]), 2)
            self.assertTrue(show.called)

    def test_efficiency_measurements_are_explicit(self):
        table = reporting.efficiency_report(20, 19, {"fps": [
            {"value": 6.25, "conditions": "Synthetic fixture, model-only"},
            {"value": 3.5, "conditions": "Synthetic fixture, end-to-end"},
        ]})
        self.assertEqual(table.loc[table.metric.eq("fps"), "status"].tolist(), ["Measured", "Measured"])
        self.assertTrue(table.loc[table.metric.eq("gflops"), "value"].isna().all())
        with self.assertRaises(ValueError):
            reporting.efficiency_report(20, 19, {"gflops": {"value": 3}})


if __name__ == "__main__":
    unittest.main()
