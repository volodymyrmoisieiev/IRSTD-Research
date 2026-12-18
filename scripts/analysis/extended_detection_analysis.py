"""Reproduce revision 4 phase 1 from frozen local evaluation artifacts."""

import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib
import numpy as np
import PIL
from PIL import Image


INTERNAL_RUN = "38d31b8e77ae0b05e711e7e083ec89ea9a5b8b7aeb391e3514f7ff68c74a0125"
EXTERNAL_RUN = "f14e353ba8e3a7137fef6992b35f0ed71764fc5a7bafc2d252319de17a2e3e33"
BUDGET = "1.00"
PRIMARY_TOLERANCE = 3
TOLERANCES = (1, 3, 5)
COUNTS = ("images", "tp", "fp", "fn")
RATES = ("object_f1", "pd", "fppi")
CONTRAST_EDGES = (0.08010166883468628, 0.11848875135183334, 0.18731649219989777)
AREA_GROUPS = ("1–4", "5–8", "9–16", "≥17")
SMALL_AREA_GROUPS = ("1", "2–4")
CONTRAST_GROUPS = ("Q1", "Q2", "Q3", "Q4", "Missing")
DENSITY_GROUPS = ("0", "1", "2", "3+")
SMALL_GT_COUNT = 30  # Descriptive flag, not a statistical test.

# Plot labels, family colors and line styles are shared across all figures.
MODELS = {
    "unet-e12": ("U-Net E12", "#0072B2", "-"),
    "dnanet-e10": ("DNANet E10", "#00875F", "--"),
    "dnanet-e12": ("DNANet E12", "#00875F", "-"),
    "segformer_imagenet-e12": ("SegFormer E12", "#7A3E9D", "-"),
    "yolo_scratch-e11": ("YOLO Scratch E11", "#B45C00", "--"),
    "yolo_scratch-e12": ("YOLO Scratch E12", "#B45C00", "-"),
    "yolo_coco-e08": ("YOLO COCO E08", "#C43B52", "--"),
    "yolo_coco-e12": ("YOLO COCO E12", "#C43B52", "-"),
}
YOLO = tuple(model for model in MODELS if model.startswith("yolo_"))
SPLITS = {
    "official_test": ("IRDST Official Test", 8130, 8341),
    "clean_test": ("IRDST Clean Test", 7954, 8165),
    "holdout": ("IRDST Development Holdout", 716, 736),
    "external_test": ("External Test (pooled)", 3267, 3852),
    "IRSTD-1k": ("IRSTD-1k", 916, 1341),
    "SIRST-V2": ("SIRST-V2", 1024, 648),
    "NUDT-SIRST": ("NUDT-SIRST", 1327, 1863),
}
CALIBRATION_SIZE = (716, 734)
AREA_SUPPORT = (
    (1431, 4039, 2076, 795, 15, 1416), (1372, 3942, 2071, 780, 6, 1366),
    (127, 356, 185, 68, 2, 125), (32, 259, 975, 2586, 10, 22),
    (21, 101, 228, 991, 8, 13), (9, 46, 167, 426, 0, 9), (2, 112, 580, 1169, 2, 0),
)
CONTRAST_SUPPORT = (
    (2408, 2108, 1901, 1924, 0), (2295, 2060, 1900, 1910, 0),
    (212, 187, 169, 168, 0), (235, 574, 1028, 2015, 0), (72, 95, 247, 927, 0),
    (55, 77, 175, 341, 0), (108, 402, 606, 747, 0),
)
CONTRAST_FRAME_SUPPORT = (
    (2404, 2100, 1894, 1889, 0), (2291, 2052, 1893, 1875, 0),
    (212, 183, 169, 166, 0), (210, 482, 907, 1611, 0), (67, 89, 217, 708, 0),
    (47, 68, 158, 288, 0), (96, 325, 532, 615, 0),
)
DENSITY_SUPPORT = (
    ((0, 0), (7919, 7919), (211, 422), (0, 0)),
    ((0, 0), (7743, 7743), (211, 422), (0, 0)),
    ((0, 0), (696, 696), (20, 40), (0, 0)),
    ((510, 0), (1880, 1880), (725, 1450), (152, 522)),
    ((0, 0), (589, 589), (249, 498), (78, 254)),
    ((510, 0), (430, 430), (56, 112), (28, 106)),
    ((0, 0), (861, 861), (420, 840), (46, 162)),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def object_metrics(counts):
    images, tp, fp, fn = counts
    return dict(zip(COUNTS, counts)) | {
        "gt_objects": tp + fn, "object_f1": ratio(2 * tp, 2 * tp + fp + fn),
        "pd": ratio(tp, tp + fn), "fppi": ratio(fp, images),
    }


def add_counts(total, counts):
    for name, count in zip(COUNTS, counts):
        total[name] += count


def totals_tuple(counter):
    return tuple(counter[name] for name in COUNTS)


def row_counts(row):
    return tuple(int(row[name]) for name in COUNTS)


def check_reference(row, original, label):
    require(row_counts(row) == row_counts(original), f"Count mismatch at {label}")
    for name in RATES:
        require(close(row[name], float(original[name])), f"Mismatch in {name} at {label}")


class Sources:
    """Record immutable inputs and validate the completion receipts used by this run."""

    def __init__(self, project):
        self.project = project
        self.hashes = {}
        self.verified_receipt_files = 0

    def sha256(self, path):
        key = os.path.relpath(path, self.project).replace(os.sep, "/")
        if key not in self.hashes:
            with path.open("rb") as handle:
                self.hashes[key] = hashlib.file_digest(handle, "sha256").hexdigest()
        return self.hashes[key]

    def json(self, path):
        self.sha256(path)
        return json.loads(path.read_text(encoding="utf-8-sig"))

    def csv(self, path):
        self.sha256(path)
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    def receipt(self, directory, filenames):
        receipt = self.json(directory / "COMPLETE.json")["payload"]["files"]
        for name in filenames:
            path = directory / name
            require(path.stat().st_size == receipt[name]["bytes"]
                    and self.sha256(path) == receipt[name]["sha256"], f"Receipt mismatch for {path}")
            self.verified_receipt_files += 1


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def notebook_matcher(notebook):
    definitions = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and "def match_objects(" in "".join(cell["source"]):
            tree = ast.parse("".join(cell["source"]))
            definitions.extend(node for node in tree.body
                               if isinstance(node, ast.FunctionDef) and node.name == "match_objects")
    require(len(definitions) == 1, "Expected exactly one match_objects definition")
    return definitions[0]


def frozen_matcher(source):
    notebook = "notebooks/05_UNet.ipynb"
    definition = notebook_matcher(source.json(source.project / notebook))
    packages = (
        "outputs/final_test_preparation/colab/27_All_Models_Final_Test_Assets.zip",
        "outputs/cross_dataset_evaluation_preparation/colab/37_Cross_Dataset_Evaluation_Assets_v2.zip",
    )
    for package in packages:
        path = source.project / package
        with ZipFile(path) as archive:
            frozen = notebook_matcher(json.loads(archive.read(notebook)))
        require(ast.dump(definition) == ast.dump(frozen), f"Matcher differs from {path.name}")
        source.sha256(path)

    # Compile the single audited function. Notebook cells and model code are never run.
    scope = {"math": math, "np": np, "LOCALIZATION_TOLERANCES": TOLERANCES,
             "PRIMARY_TOLERANCE": PRIMARY_TOLERANCE}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), notebook, "exec"), scope)
    return scope["match_objects"]


def load_references(source, internal, external, frozen):
    files = (internal / "full_test_metrics.csv", internal / "development_holdout_metrics.csv",
             external / "cross_dataset_metrics.csv")
    primary, operating = {}, {}
    for file in files:
        for row in source.csv(file):
            if row["status"] != "measured":
                continue
            model, split = row["checkpoint"], row["split"]
            tolerance, threshold = int(row["tolerance_px"]), float(row["threshold"])
            budgets = frozen[model]["thresholds"]
            cap = f'{float(row["fppi_cap"]):.2f}'
            require(threshold == budgets[cap]["threshold"], f"Unfrozen threshold in {file.name}")
            if tolerance == PRIMARY_TOLERANCE:
                key = model, split, threshold
                if key in operating:
                    check_reference(object_metrics(row_counts(row)), operating[key], key)
                operating[key] = row
            if cap == BUDGET:
                key = model, split, tolerance
                require(key not in primary, f"Duplicate reference measurement {key}")
                primary[key] = row

    keys = {(model, split, tolerance) for model in MODELS for split in SPLITS for tolerance in TOLERANCES}
    require(primary.keys() == keys and len(primary) == 168, "Missing or extra accepted metric rows")
    return primary, operating


def load_frames(source):
    processed = source.project / "data/processed"
    roles = {row["image_id"]: row["full_role"] for row in source.csv(
        processed / "irdst_joint_confirmation_roles_s20261129_v1.csv")}
    internal = source.csv(processed / "irdst_real_splits.csv")
    cohorts = {"test": {}, "holdout": {}, "external": {}}
    calibration_gt = {}
    for row in internal:
        image_id = row["image_id"]
        key = row["original_split"] + "/" + image_id
        if row["official_test"] == "True":
            splits = ("official_test", "clean_test") if row["clean_test"] == "True" else ("official_test",)
            cohorts["test"][key] = row, splits
        elif roles.get(image_id) == "full_holdout" and row["original_split"] == "train":
            cohorts["holdout"][key] = row, ("holdout",)
        elif roles.get(image_id) == "full_calibration" and row["original_split"] == "train":
            calibration_gt[key] = int(row["target_count"])

    train_ids = {row["image_id"] for row in internal if row["development_split"] == "train"}
    eda = source.csv(source.project / "outputs/eda/sample_targets.csv")
    train_contrast = [row for row in eda if row["split"] == "train" and row["stem"] in train_ids
                      and row["local_contrast"] and math.isfinite(float(row["local_contrast"]))]
    require(len(train_contrast) == 878 and len({row["stem"] for row in train_contrast}) == 850
            and np.allclose(np.quantile([float(row["local_contrast"]) for row in train_contrast], [0.25, 0.5, 0.75]),
                            CONTRAST_EDGES, rtol=0, atol=1e-14), "Train-only contrast provenance differs from audit")

    for row in source.csv(processed / "external_test_v1/manifest.csv"):
        key = row["image_id"]
        require(key not in cohorts["external"], f"Duplicate external frame {key}")
        cohorts["external"][key] = row, ("external_test", row["dataset_source"])

    observed = defaultdict(Counter)
    for frames in cohorts.values():
        for row, splits in frames.values():
            for split in splits:
                observed[split].update(images=1, gt=int(row["target_count"]))
    for split, (_, images, gt) in SPLITS.items():
        require((observed[split]["images"], observed[split]["gt"]) == (images, gt),
                f"Manifest denominator differs for {split}")
    return cohorts, calibration_gt


def load_objects(path, frames, threshold):
    selected = {}
    for row in json_lines(path):
        if row["threshold"] != threshold or row["tolerance_px"] != PRIMARY_TOLERANCE:
            continue
        key = row["image_key"]
        require(key in frames and key not in selected, f"Unexpected or duplicate object record {key}")
        manifest, splits = frames[key]
        areas, centers = row["target_areas_px"], row["target_centers_xy"]
        predicted = row["predicted_centers_xy"]
        gt, predictions = int(manifest["target_count"]), len(predicted)
        require(tuple(row["splits"]) == splits and len(areas) == len(centers) == len(row["target_boxes_xyxy"]) == gt
                and all(type(area) is int and area > 0 for area in areas), f"Invalid GT geometry for {key}")
        require(len(row["predicted_scores"]) == len(row["predicted_boxes_xyxy"]) == predictions,
                f"Invalid prediction lengths for {key}")
        target_indices, prediction_indices = set(), set()
        for match in row["matches"]:
            target, prediction = match["target_index"], match["prediction_index"]
            distance = match["distance_px"]
            require(0 <= target < gt and 0 <= prediction < predictions
                    and target not in target_indices and prediction not in prediction_indices
                    and 0 <= distance <= PRIMARY_TOLERANCE
                    and close(distance, math.dist(centers[target], predicted[prediction])),
                    f"Invalid one-to-one match for {key}")
            target_indices.add(target)
            prediction_indices.add(prediction)
        selected[key] = row, target_indices
    require(selected.keys() == frames.keys(), f"Object frame coverage differs in {path}")
    return selected


def ground_truth(row):
    return row["target_areas_px"], row["target_centers_xy"], row["target_boxes_xyxy"]


def contrast_for_frame(source, key, manifest, objects, external):
    project = source.project
    if external:
        from external_test_data import read_frame

        image, mask = read_frame(project, manifest)
    else:
        from pilot_data import decode, pixel_digest

        image = decode(project / manifest["image_path"])
        mask = decode(project / manifest["mask_path"], annotation=True) > 0
        require(pixel_digest(image) == manifest["pixel_sha256"], f"IRDST pixel digest mismatch for {key}")
    shape = int(manifest["image_height"]), int(manifest["image_width"])
    require(image.shape == mask.shape == shape and image.dtype == np.uint8
            and int(mask.sum()) == int(manifest["mask_foreground_pixels"]), f"Decoded frame differs for {key}")
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStatsWithAlgorithm(
        binary, 8, cv2.CV_32S, cv2.CCL_SAUF)
    areas, expected_centers, expected_boxes = ground_truth(objects)
    boxes = np.column_stack((stats[1:, :2], stats[1:, :2] + stats[1:, 2:4])) - 0.5
    require(stats[1:, cv2.CC_STAT_AREA].tolist() == areas and centers[1:].tolist() == expected_centers
            and boxes.tolist() == expected_boxes, f"GT component order or geometry differs for {key}")

    height, width = shape
    normalized = image.astype(np.float32) / 255
    contrasts = []
    for index, (x, y, w, h, _) in enumerate(stats[1:], 1):
        radius = max(6, 2 * max(h, w))
        x0, x1 = max(0, x - radius), min(width, x + w + radius)
        y0, y1 = max(0, y - radius), min(height, y + h + radius)
        excluded = binary[y0:y1, x0:x1].copy()
        excluded[y - y0:y + h - y0, x - x0:x + w - x0] = 1
        background = normalized[y0:y1, x0:x1][excluded == 0]
        target = normalized[y:y + h, x:x + w][labels[y:y + h, x:x + w] == index]
        contrasts.append(float(target.mean()) - float(background.mean()) if background.size else None)
    return contrasts


def frame_counts(path, frames, threshold, objects):
    seen = set()
    totals = defaultdict(Counter)
    selected = {}
    for row in json_lines(path):
        if row["threshold"] != threshold:
            continue
        key, tolerance = row["image_key"], row["tolerance_px"]
        require(key in frames and tolerance in TOLERANCES and (key, tolerance) not in seen,
                f"Unexpected or repeated count record for {key} at {tolerance} px")
        seen.add((key, tolerance))
        manifest, splits = frames[key]
        tp, fp, fn = (row[name] for name in ("tp", "fp", "fn"))
        require(tuple(row["splits"]) == splits and tp + fn == int(manifest["target_count"])
                and min(tp, fp, fn) >= 0, f"Invalid frame counts for {key}")
        if tolerance == PRIMARY_TOLERANCE:
            prediction, matched = objects[key]
            require((tp, fp, fn) == (len(matched), len(prediction["predicted_centers_xy"]) - len(matched),
                                    len(prediction["target_areas_px"]) - len(matched)),
                    f"Object and frame records differ at {key}")
            selected[key] = tp, fp, fn
        for split in splits:
            add_counts(totals[split, tolerance], (1, tp, fp, fn))

    require(len(seen) == len(frames) * len(TOLERANCES), f"Missing frame/tolerance records in {path}")
    return selected, totals


def frozen_budgets(frozen, model, threshold):
    return "|".join(cap for cap, point in frozen[model]["thresholds"].items()
                    if point["threshold"] == threshold)


def calibration_curve(source, internal, frozen, grids, calibration_gt):
    rows = []
    reference_checks = 0
    for model, grid in grids.items():
        directory = internal / "checkpoints" / model / "calibration"
        source.receipt(directory, ("metrics.csv", "per_image.jsonl.gz"))
        reference = {}
        for row in source.csv(directory / "metrics.csv"):
            threshold = float(row["threshold"])
            require(threshold not in reference and row["checkpoint"] == model and row["split"] == "calibration"
                    and int(row["tolerance_px"]) == PRIMARY_TOLERANCE, f"Invalid calibration row for {model}")
            reference[threshold] = row
        require(reference.keys() == set(grid), f"Calibration thresholds differ for {model}")
        by_threshold = defaultdict(Counter)
        seen = defaultdict(set)
        for row in json_lines(directory / "per_image.jsonl.gz"):
            threshold, key = row["threshold"], row["image_key"]
            gt = row["tp"] + row["fn"]
            require(threshold in reference and key not in seen[threshold]
                    and row["splits"] == ["calibration"] and row["tolerance_px"] == PRIMARY_TOLERANCE
                    and min(row["tp"], row["fp"], row["fn"]) >= 0
                    and calibration_gt.get(key) == gt, f"Invalid calibration frame for {model} at {threshold}")
            seen[threshold].add(key)
            add_counts(by_threshold[threshold], (1, row["tp"], row["fp"], row["fn"]))
        for threshold in grid:
            counts = object_metrics(totals_tuple(by_threshold[threshold]))
            require(seen[threshold] == calibration_gt.keys()
                    and (counts["images"], counts["gt_objects"]) == CALIBRATION_SIZE,
                    f"Calibration coverage differs for {model} at {threshold}")
            check_reference(counts, reference[threshold], (model, "calibration", threshold))
            for cap, point in frozen[model]["thresholds"].items():
                if point["threshold"] == threshold:
                    check_reference(counts, point["calibration_point"], (model, cap, "calibration"))
                    reference_checks += 1
            rows.append(curve_point(model, "calibration", threshold, frozen, counts, "calibration_sweep"))
    return rows, reference_checks


def curve_point(model, split, threshold, frozen, counts, evidence):
    return {"checkpoint": model, "split": split, "threshold": threshold,
            "tolerance_px": PRIMARY_TOLERANCE, "frozen_budgets": frozen_budgets(frozen, model, threshold),
            "primary_operating_point": threshold == frozen[model]["thresholds"][BUDGET]["threshold"],
            "evidence": evidence} | counts


def yolo_curve(path, frames, objects, grid, matcher, floor, cap, threshold):
    totals = defaultdict(Counter)
    raw_keys = set()
    minimum_score = 1.0
    max_candidates = capped_frames = 0
    for raw in json_lines(path):
        key = raw["image_key"]
        require(key in objects and key not in raw_keys, f"Unexpected or repeated raw detection frame {key}")
        raw_keys.add(key)
        record, expected_matches = objects[key]
        count = len(raw["scores"])
        scores = np.asarray(raw["scores"], dtype=np.float32)
        require(count <= cap and np.all(np.isfinite(scores)) and np.all((scores >= floor) & (scores <= 1))
                and all(len(raw[name]) == count for name in ("boxes", "centers", "grid_indices", "classes"))
                and len(set(raw["grid_indices"])) == count and set(raw["classes"]) <= {0},
                f"Invalid raw detections for {key}")
        centers = np.asarray(raw["centers"], dtype=np.float32).reshape(-1, 2)
        require(np.all(np.isfinite(centers)), f"Invalid prediction centers at {key}")
        gt_centers = record["target_centers_xy"]
        if count:
            minimum_score = min(minimum_score, float(scores.min()))
        max_candidates = max(max_candidates, count)
        capped_frames += count == cap
        keep = np.flatnonzero(scores >= threshold)
        for raw_field, saved_field in (("centers", "predicted_centers_xy"), ("scores", "predicted_scores"),
                                       ("boxes", "predicted_boxes_xyxy"), ("grid_indices", "grid_indices")):
            require([raw[raw_field][index] for index in keep] == record[saved_field],
                    f"Raw candidates differ at frozen threshold for {key} ({raw_field})")
        cached_matches = {}
        for point in grid:
            keep = np.flatnonzero(scores >= point)
            mask_key = keep.tobytes()
            if mask_key not in cached_matches:
                cached_matches[mask_key] = matcher(centers[keep], gt_centers, PRIMARY_TOLERANCE)
            matches = cached_matches[mask_key]
            if point == threshold:
                saved = [(m["prediction_index"], m["target_index"], m["distance_px"]) for m in record["matches"]]
                require(len(matches) == len(expected_matches) and len(matches) == len(saved)
                        and all(a[:2] == b[:2] and close(a[2], b[2]) for a, b in zip(matches, saved)),
                        f"Frozen YOLO matching differs for {key}")
            tp = len(matches)
            for split in frames[key][1]:
                add_counts(totals[split, point], (1, tp, len(keep) - tp, len(gt_centers) - tp))

    require(raw_keys == frames.keys(), f"Raw YOLO coverage differs in {path}")
    for split in {split for _, splits in frames.values() for split in splits}:
        for low, high in zip(grid, grid[1:]):
            require(all(totals[split, low][metric] >= totals[split, high][metric] for metric in ("tp", "fp")),
                    f"Non-nested YOLO threshold replay for {split} in {path}")
    return totals, {"frames": len(raw_keys), "minimum_saved_confidence": minimum_score,
                    "max_candidates_per_frame": max_candidates, "frames_at_detection_cap": capped_frames}


def area_group(area):
    return AREA_GROUPS[int(area > 4) + int(area > 8) + int(area > 16)]


def contrast_group(contrast):
    return "Missing" if contrast is None else CONTRAST_GROUPS[sum(contrast >= edge for edge in CONTRAST_EDGES)]


def recall_groups(frames, objects, counts, contrasts, model, threshold):
    area, contrast, density = (defaultdict(Counter) for _ in range(3))
    for key, (record, matched) in objects.items():
        areas = record["target_areas_px"]
        values = contrasts[key]
        require(len(areas) == len(values), f"Missing GT contrast coverage for {key}")
        tp, fp, fn = counts[key]
        multiplicity = DENSITY_GROUPS[min(len(areas), 3)]
        area_per_frame, contrast_per_frame = defaultdict(Counter), defaultdict(Counter)
        for index, (pixels, value) in enumerate(zip(areas, values)):
            matched_gt = index in matched
            area_per_frame["primary", area_group(pixels)].update(tp=int(matched_gt), fn=int(not matched_gt))
            contrast_per_frame[contrast_group(value)].update(tp=int(matched_gt), fn=int(not matched_gt))
            if pixels <= 4:
                subset = "1" if pixels == 1 else "2–4"
                area_per_frame["within_1_to_4", subset].update(tp=int(matched_gt), fn=int(not matched_gt))

        for split in frames[key][1]:
            density[split, multiplicity].update(images=1, tp=tp, fp=fp, fn=fn)
            for (partition, group), group_counts in area_per_frame.items():
                area[split, partition, group].update(images=1, **group_counts)
            for group, group_counts in contrast_per_frame.items():
                contrast[split, group].update(images=1, **group_counts)

    common = {"checkpoint": model, "threshold": threshold, "tolerance_px": PRIMARY_TOLERANCE}
    area_rows, contrast_rows, density_rows, empty_rows = [], [], [], []
    for split in dict.fromkeys(split for _, splits in frames.values() for split in splits):
        for partition, interval in (("primary", AREA_GROUPS), ("within_1_to_4", SMALL_AREA_GROUPS)):
            for group in interval:
                area_rows.append(recall_row(common, split, group, area[split, partition, group])
                                 | {"partition": partition, "area_unit": "native_px2"})
        for group in CONTRAST_GROUPS:
            contrast_rows.append(recall_row(common, split, group, contrast[split, group]))
        for group in DENSITY_GROUPS:
            density_rows.append(recall_row(common, split, group, density[split, group]))
        empty = density[split, "0"]
        empty_rows.append(common | {"split": split, "empty_frames": empty["images"], "fp_empty": empty["fp"],
                                    "fppi_empty": ratio(empty["fp"], empty["images"]),
                                    "fp_all_frames": sum(density[split, g]["fp"] for g in DENSITY_GROUPS)})
    return {"recall_by_area": area_rows, "recall_by_contrast": contrast_rows,
            "recall_by_target_count": density_rows, "empty_frame_fppi": empty_rows}


def recall_row(common, split, group, counts):
    gt = counts["tp"] + counts["fn"]
    return common | {"split": split, "group": group, "images": counts["images"], "gt_objects": gt,
                     "tp": counts["tp"], "fn": counts["fn"], "recall": ratio(counts["tp"], gt),
                     "small_group": 0 < gt < SMALL_GT_COUNT}


def verify_recall(tables, reference):
    rows_by_table = {}
    for table in ("recall_by_area", "recall_by_contrast", "recall_by_target_count"):
        groups = defaultdict(list)
        for row in tables[table]:
            groups[row["checkpoint"], row["split"]].append(row)
        rows_by_table[table] = dict(groups)

    for model in MODELS:
        for index, (split, (_, images, gt)) in enumerate(SPLITS.items()):
            key = model, split
            baseline = reference[model, split, PRIMARY_TOLERANCE]
            area = rows_by_table["recall_by_area"][key]
            contrast = rows_by_table["recall_by_contrast"][key]
            density = rows_by_table["recall_by_target_count"][key]
            require(tuple(row["gt_objects"] for row in area) == AREA_SUPPORT[index]
                    and tuple(row["gt_objects"] for row in contrast) == CONTRAST_SUPPORT[index]
                    and tuple(row["images"] for row in contrast) == CONTRAST_FRAME_SUPPORT[index]
                    and tuple((row["images"], row["gt_objects"]) for row in density) == DENSITY_SUPPORT[index],
                    f"Group support differs from audit for {key}")
            require(sum(row["images"] for row in density) == images, f"Image partition differs for {key}")
            require(all(sum(row[name] for row in area[len(AREA_GROUPS):]) == area[0][name]
                        for name in ("gt_objects", "tp", "fn")), f"Small-area subpartition differs for {key}")
            for rows in (area[:len(AREA_GROUPS)], contrast, density):
                require(sum(row["gt_objects"] for row in rows) == gt
                        and sum(row["tp"] for row in rows) == int(baseline["tp"])
                        and sum(row["fn"] for row in rows) == int(baseline["fn"]), f"GT partition differs for {key}")
                weighted = 0.0
                for row in rows:
                    size, recall = row["gt_objects"], row["recall"]
                    require(size == row["tp"] + row["fn"] and (recall is None) == (size == 0),
                            f"Recall denominator differs for {key}, {row['group']}")
                    if size:
                        weighted += recall * size
                require(close(weighted / gt, float(baseline["pd"])), f"Weighted recall differs for {key}")


def verify_empty(source, tables, reference):
    prior = source.csv(source.project / "results/cross_dataset/extended_analysis/empty_frame_metrics.csv")
    expected = {(r["checkpoint"], r["dataset"]): r for r in prior}
    checked = 0
    for row in tables["empty_frame_fppi"]:
        key = row["checkpoint"], row["split"]
        frames = row["empty_frames"]
        require((row["fppi_empty"] is None) == (frames == 0) and (frames or row["fp_empty"] == 0)
                and row["fp_all_frames"] == int(reference[*key, PRIMARY_TOLERANCE]["fp"]),
                f"Empty-frame denominator differs for {key}")
        if key in expected:
            previous = expected[key]
            fppi = None if previous["fppi_empty"] == "N/A" else float(previous["fppi_empty"])
            require(row["threshold"] == float(previous["threshold"])
                    and frames == int(previous["empty_frames"]) and row["fp_empty"] == int(previous["fp_empty"])
                    and close(row["fppi_empty"], fppi), f"Empty-frame FPPI differs from revision 2 for {key}")
            checked += 1
    require(checked == 24, "Expected 24 empty-frame comparisons against revision 2")
    return checked



def verify_external_gt(source, objects):
    path = source.project / "data/processed/external_test_v1/objects.csv"
    indices = set()
    for row in source.csv(path):
        key, index = row["image_id"], int(row["component_index"]) - 1
        areas, centers, _ = ground_truth(objects[key][0])
        require((key, index) not in indices and 0 <= index < len(areas)
                and int(row["area_px"]) == areas[index]
                and all(close(float(row[axis]), coord)
                        for axis, coord in zip(("center_x", "center_y"), centers[index])),
                f"External GT manifest differs for {key}")
        indices.add((key, index))
    require(len(indices) == sum(len(ground_truth(row)[0]) for row, _ in objects.values()),
            "External GT object manifest coverage differs")


def analyze(source, internal, external, workers):
    config = source.json(internal / "frozen_configuration.json")
    other_config = source.json(external / "37_Cross_Dataset_Evaluation_Frozen.json")
    require(source.json(external / "ACCEPTED.json")["mode"] == "full", "External results must be the Full run")
    frozen = source.json(internal / "frozen_operating_points.json")
    require(frozen.keys() == MODELS.keys(), "Unexpected frozen checkpoint roster")
    detector = config["detector"]
    floor, cap = detector["floor"], detector["cap"]
    require(detector == other_config["detector"] and detector["branch"] == "one2one"
            and detector["nms"] is False and floor == 0.001 and cap == 300,
            "YOLO candidate generation differs from the audited configuration")
    segmentation_grid = config["evaluation"]["policy"]["thresholds"]
    grids = {model: sorted(segmentation_grid + config["evaluation"]["yolo_grid_extension"])
             if model in YOLO else sorted(segmentation_grid) for model in MODELS}
    require(all(len(grids[model]) == len(set(grids[model])) == (30 if model in YOLO else 25)
                for model in MODELS) and all(grids[model][0] == floor for model in YOLO),
            "Test confidence grid exceeds verified candidate coverage")

    source.sha256(Path(__file__).resolve())
    for name in ("notebooks/pilot_data.py", "notebooks/external_test_data.py"):
        source.sha256(source.project / name)
    sys.path.insert(0, str(source.project / "notebooks"))
    matcher = frozen_matcher(source)
    reference, operating = load_references(source, internal, external, frozen)
    cohorts, calibration_gt = load_frames(source)
    tables = defaultdict(list)
    tables["pd_fppi_calibration"], calibration_checks = calibration_curve(source, internal, frozen, grids, calibration_gt)
    require(len(tables["pd_fppi_calibration"]) == 220, "Expected 220 stored calibration sweep points")
    private_targets = []
    yolo_coverage = {}
    checked_test_points = set()
    checked_counts = 0
    cv2.setNumThreads(1)
    for cohort, frames in cohorts.items():
        print(f"Checking {cohort} ({len(frames):,} frames)", flush=True)
        canonical = contrasts = None
        for model in MODELS:
            threshold = frozen[model]["thresholds"][BUDGET]["threshold"]
            directory = (external / "checkpoints" / model if cohort == "external"
                         else internal / "checkpoints" / model / cohort)
            has_raw = model in YOLO and cohort != "holdout"
            inputs = ["per_image.jsonl.gz", "per_object.jsonl.gz"]
            if has_raw:
                inputs.append("raw_boxes.jsonl.gz")
            source.receipt(directory, inputs)
            objects = load_objects(directory / "per_object.jsonl.gz", frames, threshold)
            geometry = {key: ground_truth(row) for key, (row, _) in objects.items()}
            if canonical is None:
                canonical = geometry
                if cohort == "external":
                    verify_external_gt(source, objects)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    def measure(key):
                        return contrast_for_frame(source, key, frames[key][0], objects[key][0], cohort == "external")

                    contrasts = dict(zip(frames, pool.map(measure, frames)))
                for key, values in contrasts.items():
                    for index, value in enumerate(values):
                        private_targets.append({"cohort": cohort, "image_key": key, "target_index": index,
                                                "gt_area_px": canonical[key][0][index], "local_contrast": value})
            else:
                require(canonical == geometry, f"GT geometry differs across checkpoints on {cohort}, {model}")

            by_frame, totals = frame_counts(directory / "per_image.jsonl.gz", frames, threshold, objects)
            checked_counts += len(by_frame) * len(TOLERANCES)
            for (split, tolerance), counter in totals.items():
                counts = object_metrics(totals_tuple(counter))
                tag = model, split, tolerance
                check_reference(counts, reference[tag], tag)
                tables["localization_tolerance_metrics"].append(
                    {"checkpoint": model, "split": split, "threshold": threshold,
                     "fppi_cap": float(BUDGET), "tolerance_px": tolerance} | counts)
                if model not in YOLO and tolerance == PRIMARY_TOLERANCE and cohort != "holdout":
                    tables["pd_fppi_segmentation_test_points"].append(
                        curve_point(model, split, threshold, frozen, counts, "frozen_point_only"))

            for name, rows in recall_groups(frames, objects, by_frame, contrasts, model, threshold).items():
                tables[name].extend(rows)

            if has_raw:
                results, coverage = yolo_curve(directory / "raw_boxes.jsonl.gz", frames, objects,
                                               grids[model], matcher, floor, cap, threshold)
                yolo_coverage[f"{cohort}/{model}"] = coverage
                for (split, point), counter in sorted(results.items()):
                    counts = object_metrics(totals_tuple(counter))
                    _, images, gt = SPLITS[split]
                    require((counts["images"], counts["gt_objects"]) == (images, gt),
                            f"Sweep denominator differs for {model}, {split}, {point}")
                    key = model, split, point
                    if key in operating:
                        check_reference(counts, operating[key], key)
                        checked_test_points.add(key)
                    tables["pd_fppi_yolo_test"].append(curve_point(
                        model, split, point, frozen, counts, "saved_yolo_candidates"))

    expected_test = {key for key in operating if key[0] in YOLO and key[1] != "holdout"}
    require(checked_test_points == expected_test and len(tables["pd_fppi_yolo_test"]) == 720,
            "Missing YOLO frozen operating point or sweep row")
    require(len(tables["pd_fppi_segmentation_test_points"]) == 24, "Missing segmentation marker")
    require(checked_counts == 290712 and len(private_targets) == 12929, "Unexpected evaluation coverage")
    verify_recall(tables, reference)
    empty_checks = verify_empty(source, tables, reference)

    by_tolerance = {(row["checkpoint"], row["split"], row["tolerance_px"]): row
                    for row in tables["localization_tolerance_metrics"]}
    require(by_tolerance.keys() == reference.keys()
            and len(tables["localization_tolerance_metrics"]) == 168, "Incomplete localization comparison")
    for model in MODELS:
        for split in SPLITS:
            rows = [by_tolerance[model, split, tolerance] for tolerance in TOLERANCES]
            one, three, five = (row["object_f1"] for row in rows)
            require(one <= three <= five, f"Unexpected F1 decrease with tolerance at {model}/{split}")
            tables["localization_tolerance_deltas"].append(
                {"checkpoint": model, "split": split, "threshold": rows[0]["threshold"],
                 "fppi_cap": float(BUDGET), "f1_1_px": one, "f1_3_px": three, "f1_5_px": five,
                 "delta_3_minus_1_pp": 100 * (three - one), "delta_5_minus_3_pp": 100 * (five - three),
                 "delta_5_minus_1_pp": 100 * (five - one)})
    for rows in tables.values():
        rows.sort(key=lambda row: (list(MODELS).index(row["checkpoint"]),
                                   list(SPLITS).index(row["split"]) if row["split"] in SPLITS else -1,
                                   row.get("tolerance_px", 0), row["threshold"]))
    checks = {"localization_rows_matched": len(by_tolerance), "frame_tolerance_records_checked": checked_counts,
              "unique_contrast_frames": sum(map(len, cohorts.values())), "unique_gt_contrast_records": len(private_targets),
              "recall_partitions_checked": len(MODELS) * len(SPLITS) * 3,
              "small_area_subpartitions_checked": len(MODELS) * len(SPLITS),
              "empty_frame_rows_matched_to_revision_2": empty_checks,
              "calibration_frozen_budget_checks": calibration_checks,
              "test_yolo_frozen_operating_points_checked": len(checked_test_points),
              "verified_receipt_files": source.verified_receipt_files}
    metadata = {"matching": config["evaluation"]["matching"], "coordinate_unit": "native px",
                "primary_fppi_cap": float(BUDGET), "primary_tolerance_px": PRIMARY_TOLERANCE,
                "detector": detector, "threshold_grids": grids,
                "yolo_test_range": [floor, max(grids[YOLO[0]])], "yolo_candidate_coverage": yolo_coverage,
                "contrast": {"train_gt": 878, "train_images": 850, "edges": CONTRAST_EDGES,
                             "closure": "left", "unit": "normalized 8-bit intensity difference"},
                "small_group_gt_below": SMALL_GT_COUNT}
    return dict(tables), private_targets, metadata, checks



def archive_metadata(source, internal, external):
    internal_rows = source.csv(internal / "RAW_PROBABILITY_SHARDS.csv")
    external_rows = source.json(external.parent / "DRIVE_METADATA.json")["files"]
    size_internal = [int(row["bytes"]) for row in internal_rows]
    size_external = [size for name, (_, size, _) in external_rows.items()
                     if name.startswith("full/") and name.endswith(".npz")]
    require((len(size_internal), sum(size_internal), len(size_external), sum(size_external))
            == (256, 42584209598, 104, 12439650546), "Phase 2 archive inventory differs from audit")
    return {"internal_shards": len(size_internal), "external_shards": len(size_external),
            "internal_bytes": sum(size_internal), "external_bytes": sum(size_external),
            "total_bytes": sum(size_internal) + sum(size_external),
            "largest_compressed_shard_bytes": max(size_internal + size_external), "payloads_read": 0}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: csv_value(value) for key, value in row.items()} for row in rows)


def csv_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_figure(fig, path, plt):
    fig.savefig(path.with_suffix(".png"), dpi=300)
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    plt.close(fig)


def plot_tables(tables, directory):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.labelcolor": "#263340", "text.color": "#1B2733", "xtick.color": "#263340",
        "ytick.color": "#263340", "grid.color": "#DCE4EB", "grid.linewidth": 0.65,
        "svg.fonttype": "none", "svg.hashsalt": "extended_detection_analysis_phase_1",
    })

    def panels(splits, title, models, x, y, note=None, dot_only=False):
        cols = 2 if len(splits) > 1 else 1
        nrows = math.ceil(len(splits) / cols)
        fig, axes = plt.subplots(nrows, cols, figsize=(11 if cols == 2 else 8.6, 2.65 * nrows + 1.45),
                                 squeeze=False)
        layout = fig.subplotpars
        fig.subplots_adjust(left=0.09, right=0.975, bottom=0.7 / fig.get_figheight(),
                            top=1 - 1.15 / fig.get_figheight(), hspace=0.56, wspace=0.24)
        fig.suptitle(title, x=layout.left, y=1 - 0.15 / fig.get_figheight(), ha="left",
                     fontsize=16, fontweight="bold")
        from matplotlib.lines import Line2D

        handles = []
        for model in models:
            name, color, style = MODELS[model]
            handles.append(Line2D([], [], color=color, linestyle="none" if dot_only else style, marker="o",
                                  markerfacecolor="white" if dot_only and style == "--" else color,
                                  markersize=4.5, linewidth=1.25, label=name))
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(layout.left, 1 - 0.47 / fig.get_figheight()),
                   frameon=False, ncols=min(4, len(models)), borderaxespad=0, columnspacing=1.5)
        axes_used = {}
        for ax, split in zip(axes.flat, splits):
            name, images, gt = SPLITS[split] if split in SPLITS else ("IRDST Full Calibration", *CALIBRATION_SIZE)
            ax.set_title(f"{name}  |  {images:,} frames · {gt:,} GT", loc="left")
            ax.grid(axis="y")
            axes_used[split] = ax
        for ax in list(axes.flat)[len(splits):]:
            ax.set_visible(False)
        fig.supxlabel(x, y=0.24 / fig.get_figheight(), fontsize=10)
        fig.supylabel(y, x=0.02, fontsize=10)
        if note:
            fig.text(layout.left, 0.048 / fig.get_figheight(), note, fontsize=8, color="#435567")
        return fig, axes_used

    f1 = tables["localization_tolerance_metrics"]
    fig, axes = panels(tuple(SPLITS), "Object F1 by localization tolerance", MODELS,
                       "Centroid tolerance (native pixels)", "Object F1",
                       "Frozen thresholds from the 1.00 calibration FPPI budget. All panels use the same F1 scale.")
    for split, ax in axes.items():
        ax.set(xticks=TOLERANCES, xlim=(0.7, 5.3), ylim=(0, 1.025))
        for model, (_, color, style) in MODELS.items():
            rows = [r for r in f1 if r["split"] == split and r["checkpoint"] == model]
            ax.plot(TOLERANCES, [r["object_f1"] for r in rows], color=color, linestyle=style,
                    linewidth=1.35, marker="o", markersize=3.7)
    save_figure(fig, directory / "localization_tolerance", plt)

    for table, splits, models, title, note in (
        ("pd_fppi_calibration", ("calibration",), tuple(MODELS), "Pd–FPPI on Full Calibration",
         "Measured thresholds at 3 px. Rings mark the frozen operating points for the 1.00 FPPI budget."),
        ("pd_fppi_yolo_test", tuple(split for split in SPLITS if split != "holdout"), YOLO,
         "YOLO Pd–FPPI on test sets",
         "Measured thresholds from 0.001 to 0.999 at 3 px. Rings mark the unchanged primary operating points."),
    ):
        fig, axes = panels(splits, title, models, "False positives per image (symlog scale)",
                           "Probability of detection (Pd)", note)
        for split, ax in axes.items():
            right = max(r["fppi"] for r in tables[table] if r["split"] == split)
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set(xlim=(0, max(0.012, right * 1.18)), ylim=(0, 1.035))
            ax.axvline(0, color="#9BAAB8", linewidth=0.55)
            for model in models:
                _, color, style = MODELS[model]
                rows = [r for r in tables[table] if r["split"] == split and r["checkpoint"] == model]
                ax.plot([r["fppi"] for r in rows], [r["pd"] for r in rows], color=color, linestyle=style,
                        linewidth=1.2, marker=".", markersize=3.1, clip_on=False)
                point = next(r for r in rows if r["primary_operating_point"])
                ax.scatter(point["fppi"], point["pd"], s=53, edgecolors=color, facecolors="white",
                           linewidths=1.3, zorder=5, clip_on=False)
        save_figure(fig, directory / table, plt)

    for table, title, xlabel, note in (
        ("recall_by_area", "Recall by ground-truth target area", "GT component area (native px²)",
         "Right of divider: subgroups of 1–4 px². n = GT objects. * Fewer than 30 GT (potentially unstable)."),
        ("recall_by_contrast", "Recall by local target contrast", "Local contrast group (fixed Train quartiles)",
         "Edges: 0.0801, 0.1185, 0.1873. n = GT objects. * Fewer than 30 GT (potentially unstable)."),
        ("recall_by_target_count", "Recall by number of targets in a frame", "Ground-truth objects per frame",
         "n = GT objects. * Fewer than 30 GT (potentially unstable). Empty frames have undefined Recall."),
    ):
        fig, axes = panels(tuple(SPLITS), title, MODELS, xlabel, "Object Recall at 3 px", note, dot_only=True)
        for split, ax in axes.items():
            base = [r for r in tables[table] if r["split"] == split and r["checkpoint"] == next(iter(MODELS))]
            positions = np.arange(len(base))
            labels = []
            for row in base:
                group = row["group"]
                if table == "recall_by_area" and row["partition"] == "within_1_to_4":
                    group = f"{group} (sub)"
                elif table == "recall_by_target_count" and group == "0" and row["images"]:
                    group = f"0 ({row['images']} frames)"
                prefix = "*" if row["small_group"] else ""
                labels.append(f"{group}{prefix}\nn={row['gt_objects']:,}")
            ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1.055),
                   xlim=(-0.5, len(base) - 0.5), yticks=(0, 0.25, 0.5, 0.75, 1))
            ax.tick_params(axis="x", labelsize=8)
            if table == "recall_by_area":
                ax.axvline(3.5, color="#9BAAB8", linestyle=":", linewidth=1)
            for shift, (model, (_, color, style)) in zip(np.linspace(-0.29, 0.29, len(MODELS)), MODELS.items()):
                rows = [r for r in tables[table] if r["split"] == split and r["checkpoint"] == model]
                values = [np.nan if row["recall"] is None else row["recall"] for row in rows]
                ax.scatter(positions + shift, values, s=19, edgecolors=color,
                           facecolors="white" if style == "--" else color, linewidths=1, zorder=3, clip_on=False)
        save_figure(fig, directory / table, plt)

    rows = [row for row in tables["empty_frame_fppi"] if row["split"] == "SIRST-V2"]
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    fig.subplots_adjust(left=0.23, right=0.94, top=0.79, bottom=0.19)
    fig.suptitle("False positives on SIRST-V2 empty frames", x=0.23, ha="left",
                 fontsize=15, fontweight="bold")
    ax.set_title("510 empty frames · frozen operating points · 3 px matching", loc="left", pad=9)
    values = [row["fppi_empty"] for row in rows]
    bars = ax.barh([MODELS[row["checkpoint"]][0] for row in rows], values,
                   color=[MODELS[row["checkpoint"]][1] for row in rows], height=0.55)
    ax.invert_yaxis()
    ax.set(xlabel="False positives per empty frame", xlim=(0, 1.21 * max(values)))
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4)
    ax.grid(axis="x")
    save_figure(fig, directory / "empty_frame_fppi", plt)


def verify_exports(directory, tables):
    from xml.etree import ElementTree

    payload = json.loads((directory / "extended_detection_metrics.json").read_text(encoding="utf-8"))
    require(payload["tables"] == tables, "Aggregate JSON differs from in-memory results")
    for name, rows in payload["tables"].items():
        with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames == list(rows[0])
                    and list(reader) == [{key: csv_value(value) for key, value in row.items()} for row in rows],
                    f"CSV and JSON differ for {name}")

    plots = sorted(p.stem for p in directory.glob("*.png"))
    require(len(plots) == 7 and plots == sorted(p.stem for p in directory.glob("*.svg")),
            "Expected seven complete PNG/SVG plot pairs")
    details = {}
    for name in plots:
        with Image.open(directory / f"{name}.png") as image:
            width, height = image.size
            dpi_x, dpi_y = image.info["dpi"]
            require(image.format == "PNG" and width >= 2000 and height >= 1000
                    and abs(dpi_x - 300) < 0.1 and abs(dpi_y - 300) < 0.1, f"Invalid PNG export {name}")
            lo, hi = image.convert("L").getextrema()
            require(hi - lo > 120, f"PNG lacks visible content for {name}")
        with Image.open(directory / f"{name}.png") as image:
            image.verify()
        root = ElementTree.parse(directory / f"{name}.svg").getroot()
        svg = "{http://www.w3.org/2000/svg}"
        labels = [text.text for text in root.iter(svg + "text") if text.text]
        require(root.tag == svg + "svg" and root.get("viewBox") and len(labels) >= 12
                and any(p.tag == svg + "path" for p in root.iter()), f"Invalid SVG export {name}")
        details[name] = {"png_pixels": [width, height], "dpi": 300, "svg_text_labels": len(labels)}
    return details


def write_private(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows({key: csv_value(value) for key, value in row.items()} for row in rows)
    temporary.replace(path)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Research project with local data, notebooks, and accepted artifacts.")
    parser.add_argument("--internal-run", type=Path, default=Path("outputs/final_test") / INTERNAL_RUN)
    parser.add_argument("--external-run", type=Path,
                        default=Path("outputs/cross_dataset_evaluation") / EXTERNAL_RUN / "full")
    parser.add_argument("--out", type=Path, default=Path("results/extended_detection_analysis"))
    parser.add_argument("--private-out", type=Path, default=Path("outputs/extended_detection_analysis"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="CPU threads for image decoding and contrast measurements.")
    parser.add_argument("--compare-to", type=Path,
                        help="Require byte-identical aggregate CSV, JSON and plot exports from a previous run.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main():
    args = cli()
    project = args.project.resolve()
    internal, external, out, private = [(project / path).resolve() for path in
                                        (args.internal_run, args.external_run, args.out, args.private_out)]
    require(out != private and not out.is_relative_to(private) and not private.is_relative_to(out),
            "Public-ready aggregates and private GT cache need distinct output directories")
    protected = (internal, external.parent, project / "data", project / "notebooks", project / "checkpoints",
                 project / "results/final_test", project / "results/cross_dataset")
    require(all(not target.is_relative_to(path) and not path.is_relative_to(target)
                for target in (out, private) for path in protected), "Output directory overlaps evaluation inputs")
    source = Sources(project)
    tables, targets, metadata, checks = analyze(source, internal, external, args.workers)
    metadata["archive_plan"] = archive_metadata(source, internal, external)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extended-analysis-", dir=out.parent) as temporary:
        staged = Path(temporary)
        for name, rows in tables.items():
            write_csv(staged / f"{name}.csv", rows)
        write_json(staged / "extended_detection_metrics.json", {"metadata": metadata, "tables": tables})
        plot_tables(tables, staged)
        plots = verify_exports(staged, tables)
        file_hashes = {path.name: source.sha256(path) for path in sorted(staged.iterdir())}
        for path in staged.iterdir():
            source.hashes.pop(os.path.relpath(path, project).replace(os.sep, "/"))
        if args.compare_to:
            previous = (project / args.compare_to).resolve()
            old = json.loads((previous / "verification.json").read_text(encoding="utf-8"))
            require(old["files_sha256"] == file_hashes, "Export hashes differ from the previous run")
            for name, digest in file_hashes.items():
                with (previous / name).open("rb") as handle:
                    require(hashlib.file_digest(handle, "sha256").hexdigest() == digest,
                            f"Previous run output failed its verification hash for {name}")
        verification = {"status": "passed", "checks": checks, "table_rows": {k: len(v) for k, v in tables.items()},
                        "plot_checks": plots, "files_sha256": file_hashes, "input_sha256": source.hashes,
                        "reproducibility": {"comparison_performed": args.compare_to is not None,
                                            "identical_exports": len(file_hashes) if args.compare_to else None},
                        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                                     "opencv": cv2.__version__, "pillow": PIL.__version__,
                                     "matplotlib": matplotlib.__version__}}
        write_json(staged / "verification.json", verification)
        private.mkdir(parents=True, exist_ok=True)
        write_private(private / "gt_local_contrast.csv.gz", targets)
        out.mkdir(parents=True, exist_ok=True)
        for name in [*file_hashes, "verification.json"]:
            (staged / name).replace(out / name)
    print(f"Verified {sum(map(len, tables.values())):,} aggregate rows and {len(plots)} plot pairs.", flush=True)


if __name__ == "__main__":
    main()
