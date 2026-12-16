"""Reporting shared by the IRDST-real model notebooks."""

import json
import math
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


PRIMARY_TOLERANCE = 3
PILOT_FPPI_LIMITS = (0.0, 0.1, 0.5, 1.0)
CLASSES = ("Background", "Foreground")
COLORS = {"tp": "#007a54", "fp": "#d66a00", "fn": "#ad3971", "gt": "#1767a1"}
DPI = 160
COMMON_METRICS = {
    "object_f1": "Object F1 (3 px)", "pd": "Probability of Detection (3 px)",
    "object_precision": "Object Precision (3 px)", "fppi": "FPPI (3 px)",
}
PIXEL_METRICS = {
    "global_iou": "Pixel IoU", "niou": "nIoU", "dice": "Dice",
    "pixel_precision": "Foreground Precision", "pixel_recall": "Foreground Recall",
    "pixel_fa": "Pixel Fa (FP / valid pixel)",
}
BOX_METRICS = {"box_precision": "Box Precision (IoU ≥ 0.50)", "box_recall": "Box Recall (IoU ≥ 0.50)",
               "ap50": "AP@0.5", "ap50_95": "AP@0.5:0.95"}
SPLIT_FOLDERS = {"Validation": "validation", "Official Test": "official_test", "Clean Test": "clean_test"}


def run_directory(model_output, experiment, run_id):
    if not run_id:
        return None
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", part) for part in (experiment, run_id)):
        raise ValueError("Experiment and run IDs must use letters, digits, hyphens, or underscores.")
    return Path(model_output) / experiment / run_id


def publish_table(table, output, name, *, show=True):
    if table.empty:
        return
    if show:
        display(table)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / f"{name}.csv", index=False)
        table.to_json(output / f"{name}.json", orient="records", double_precision=15, force_ascii=False)


def publish_metadata(metadata, output, name):
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{name}.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


def publish_figure(fig, output, name):
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / f"{name}.png", dpi=DPI, facecolor="white")
    plt.show()
    plt.close(fig)


def history_schema(kind, loss_components, optional_components=()):
    metrics = PIXEL_METRICS if kind == "segmentation" else BOX_METRICS
    loss_names = ("loss", *loss_components)
    return {
        "required": ["epoch", "learning_rate", *(f"{split}_{name}" for name in loss_names
                      for split in ("train", "val")), *(f"val_{name}" for name in COMMON_METRICS),
                     *(f"val_{name}" for name in metrics)],
        "optional": [
            "training_time_s", "validation_time_s", "next_learning_rate", "global_optimizer_step",
            "amp_overflows", "physical_batch_size", "effective_batch_size", "best_checkpoint", "early_stopping",
            *(f"{split}_{name}" for split in ("train", "val") for name in
              ("images", "images_per_second", "loader_wait_s", "metric_time_s",
               "peak_allocated_bytes", "peak_reserved_bytes", "max_input_height", "max_input_width",
               "max_original_height", "max_original_width")),
            *(f"{split}_{name}" for name in optional_components for split in ("train", "val")),
        ],
        "metadata": ["best_checkpoint_epoch", "early_stopping_epoch", "evaluation_label"],
    }


def plot_history(history, milestones, kind, loss_components, optional_components=(), output=None):
    if history is None or history.empty:
        return False
    schema = history_schema(kind, loss_components, optional_components)
    missing = set(schema["required"]) - set(history.columns)
    if missing:
        raise ValueError(f"Missing history columns: {', '.join(sorted(missing))}")
    history = history.copy()
    evaluation_label = milestones.get("evaluation_label", "Validation")
    numeric_columns = [name for name in (*schema["required"], *schema["optional"]) if name in history]
    history[numeric_columns] = history[numeric_columns].apply(pd.to_numeric)
    history = history.sort_values("epoch")
    epochs = history["epoch"].to_numpy(dtype=float)
    if not np.all(np.isfinite(epochs) & (epochs >= 1) & (epochs == np.floor(epochs))) or len(set(epochs)) != len(epochs):
        raise ValueError("History requires distinct positive integer epochs.")
    markers = {"best_checkpoint_epoch": ("Best checkpoint", "--"), "early_stopping_epoch": ("Early stop", ":")}
    for key in markers:
        if milestones.get(key) is not None and milestones[key] not in epochs:
            raise ValueError(f"{key} must be a recorded epoch.")

    def panel_grid(panels, filename, columns):
        rows = math.ceil(len(panels) / columns)
        fig, axes = plt.subplots(rows, columns, figsize=(4.25 * columns, 2.75 * rows),
                                 squeeze=False, layout="constrained")
        for axis, (title, series) in zip(axes.flat, panels):
            for column, label in series:
                axis.plot(epochs, history[column], marker="o", markersize=3, label=label)
            for key, (label, style) in markers.items():
                if milestones.get(key) is not None:
                    axis.axvline(milestones[key], color="0.35", linestyle=style, label=label)
            axis.set(title=title, xlabel="Epoch", ylabel=title)
            axis.grid(alpha=0.25)
            if any(label for _, label in series) or any(milestones.get(key) is not None for key in markers):
                axis.legend(fontsize=8)
        for axis in list(axes.flat)[len(panels):]:
            axis.set_visible(False)
        publish_figure(fig, output, filename)

    losses = []
    for name in ("loss", *loss_components, *optional_components):
        present = [(f"{split}_{name}", label) for split, label in (("train", "Train"), ("val", evaluation_label))
                   if f"{split}_{name}" in history and history[f"{split}_{name}"].notna().any()]
        if present:
            losses.append(("Total loss" if name == "loss" else name.replace("_", " "), present))
    if losses:
        panel_grid(losses, "learning_losses", min(3, len(losses)))
    panel_grid([(label, [(f"val_{name}", evaluation_label)]) for name, label in COMMON_METRICS.items()]
               + [("Learning rate", [("learning_rate", None)])], "learning_common", 3)
    metrics = PIXEL_METRICS if kind == "segmentation" else BOX_METRICS
    panel_grid([(label, [(f"val_{name}", evaluation_label)]) for name, label in metrics.items()],
               f"learning_{kind}", 3)
    return True


def read_history(output):
    if output is None or not (output / "history.csv").is_file():
        return None, {}
    path = output / "history_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    try:
        return pd.read_csv(output / "history.csv"), metadata
    except pd.errors.EmptyDataError:
        return None, metadata


def pixel_confusion_report(pixel_counts, valid_pixels):
    tp, fp, fn = map(int, pixel_counts)
    tn = int(valid_pixels) - tp - fp - fn
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("Pixel counts must be consistent with the valid-pixel total.")
    matrix = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diagonal = np.diag(matrix)
    precision = np.divide(diagonal, predicted, out=np.zeros(2), where=predicted > 0)
    recall = np.divide(diagonal, support, out=np.zeros(2), where=support > 0)
    f1 = np.divide(2 * diagonal, support + predicted, out=np.zeros(2), where=support + predicted > 0)
    scores = np.column_stack((precision, recall, f1))
    weighted = support @ scores / support.sum() if support.sum() else np.zeros(3)
    classification = pd.DataFrame(np.vstack((scores, scores.mean(axis=0), weighted)),
                                  columns=("precision", "recall", "f1_score"))
    classification.insert(0, "class", [*CLASSES, "Macro avg", "Weighted avg"])
    classification["support"] = [*support, support.sum(), support.sum()]
    normalized = np.divide(matrix, support[:, None], out=np.zeros((2, 2)), where=support[:, None] > 0)
    return classification, matrix, normalized


def publish_pixel_report(pixel_counts, valid_pixels, title, output):
    report, absolute, normalized = pixel_confusion_report(pixel_counts, valid_pixels)
    publish_table(report, output, "pixel_classification")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, matrix, name, fmt, maximum in zip(axes, (absolute, normalized),
            ("Pixel counts", "Row-normalized fractions"), (",d", ".3f"), (max(1, absolute.max()), 1)):
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        axis.set(title=name, xlabel="Predicted class", ylabel="Ground truth",
                 xticks=[0, 1], yticks=[0, 1], xticklabels=CLASSES, yticklabels=CLASSES)
        for row, col in np.ndindex(matrix.shape):
            value = matrix[row, col]
            axis.text(col, row, format(value, fmt), color="white" if value > maximum * 0.55 else "black",
                      ha="center", va="center")
        table = pd.DataFrame(matrix, columns=CLASSES).assign(ground_truth=CLASSES)
        publish_table(table[["ground_truth", *CLASSES]], output,
                      "pixel_confusion_counts" if fmt == ",d" else "pixel_confusion_normalized", show=False)
    fig.suptitle(title)
    publish_figure(fig, output, "pixel_confusion")


def segmentation_frame(frame):
    probability, target, valid = (np.asarray(frame[key]) for key in ("probability", "target", "valid_mask"))
    if probability.ndim != 2 or probability.shape != target.shape or probability.shape != valid.shape:
        raise ValueError("Provide aligned 2-D probability, target and valid-mask arrays.")
    height, width = frame["original_shape"]
    if not (0 < height <= probability.shape[0] and 0 < width <= probability.shape[1]):
        raise ValueError("Invalid original image dimensions.")
    region = np.s_[:height, :width]
    cropped_valid = valid[region].astype(bool)
    if not cropped_valid.any() or cropped_valid.sum() != np.count_nonzero(valid):
        raise ValueError("Expected a nonempty valid region within the original image.")
    probability = np.where(cropped_valid, probability[region], 0).astype(np.float32)
    if not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1)):
        raise ValueError("Expected finite valid probabilities in [0, 1].")
    target = cropped_valid & (target[region] > 0)
    if frame.get("flipped", False):
        probability, target, cropped_valid = (array[:, ::-1] for array in (probability, target, cropped_valid))
    return probability, target, cropped_valid


class PixelPR:
    """Uniform probability bins, accumulated one original image at a time."""

    def __init__(self, bins=1024):
        if not isinstance(bins, int) or bins < 2:
            raise ValueError("Pixel PR needs at least two probability bins.")
        self.bins = bins
        self.foreground = np.zeros(bins, dtype=np.int64)
        self.background = np.zeros(bins, dtype=np.int64)

    def update(self, probability, target, valid):
        indices = np.minimum((probability[valid] * self.bins).astype(np.int64), self.bins - 1)
        positive = target[valid]
        foreground = np.bincount(indices[positive], minlength=self.bins)
        self.foreground += foreground
        self.background += np.bincount(indices, minlength=self.bins) - foreground

    def curve(self):
        tp = np.cumsum(self.foreground[::-1])
        fp = np.cumsum(self.background[::-1])
        if not (tp[-1] + fp[-1]):
            return pd.DataFrame(), None
        precision = np.divide(tp, tp + fp, out=np.zeros(self.bins), where=(tp + fp) > 0)
        recall = tp / tp[-1] if tp[-1] else np.zeros(self.bins)
        table = pd.DataFrame({"threshold": np.arange(self.bins - 1, -1, -1) / self.bins,
                              "precision": precision, "recall": recall, "tp": tp, "fp": fp})
        occupied = (self.foreground + self.background)[::-1] > 0
        auc = float(np.trapezoid(np.r_[1, precision[occupied]], np.r_[0, recall[occupied]])) if tp[-1] else None
        return table, auc


def segmentation_sweep(frames, thresholds, tolerances, accumulator, metric_results, *, pixel_pr=True):
    metrics = accumulator(thresholds=thresholds, tolerances=tolerances)
    histogram = PixelPR() if pixel_pr else None
    for frame in frames:
        probability, target, valid = segmentation_frame(frame)
        metrics._accumulate_image(probability, target, valid)
        if histogram is not None:
            histogram.update(probability, target, valid)
    if not metrics.images:
        return pd.DataFrame(), {}, histogram
    results = metric_results(metrics)
    object_rows = []
    for threshold, result in results.items():
        for tolerance, scores in result["object"].items():
            counts = metrics.objects[threshold][tolerance]
            object_rows.append({"threshold": threshold, "tolerance_px": tolerance,
                                **{key: counts[key] for key in ("tp", "fp", "fn")}, **scores})
    return pd.DataFrame(object_rows), {"accumulator": metrics, "scores": results}, histogram


def operating_threshold(split, checkpoint_id, points, frozen=None):
    if split not in SPLIT_FOLDERS or not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("Provide a protocol evaluation split and a trained checkpoint ID.")
    if frozen is None:
        if split != "Validation":
            raise ValueError("Test reporting requires the frozen Validation operating point.")
        primary = points[points["tolerance_px"] == PRIMARY_TOLERANCE]
        if primary.empty:
            raise ValueError("No Validation points are available at 3 px.")
        best = primary.sort_values(["object_f1", "fppi", "threshold"], ascending=[False, True, True]).iloc[0]
        return {"checkpoint_id": checkpoint_id, "selected_on": "Validation", "threshold": float(best.threshold),
                "tolerance_px": PRIMARY_TOLERANCE}
    if (frozen.get("selected_on") != "Validation" or frozen.get("checkpoint_id") != checkpoint_id
            or frozen.get("tolerance_px") != PRIMARY_TOLERANCE or not 0 <= frozen.get("threshold", -1) <= 1):
        raise ValueError("The frozen operating point must come from Validation for this checkpoint at 3 px.")
    return frozen


def pilot_fppi_points(points):
    """Find measured points at or below each common FPPI cap."""
    primary = points.loc[points["tolerance_px"] == PRIMARY_TOLERANCE]
    rows = []
    for limit in PILOT_FPPI_LIMITS:
        eligible = primary.loc[primary.fppi <= limit]
        if eligible.empty:
            rows.append({"fppi_limit": limit, "available": False})
            continue
        point = eligible.sort_values(["pd", "object_f1", "fppi", "threshold"],
                                     ascending=[False, False, True, True]).iloc[0]
        rows.append({"fppi_limit": limit, "available": True, **point.to_dict()})
    return pd.DataFrame(rows)


def pilot_sweep_summary(results, fixed_threshold):
    rows = [dict(threshold=threshold, tolerance_px=PRIMARY_TOLERANCE,
                 **result["object"][PRIMARY_TOLERANCE], **result["pixel"])
            for threshold, result in results.items()]
    points = pd.DataFrame(rows)
    best = points.sort_values(["object_f1", "fppi", "threshold"], ascending=[False, True, True]).iloc[0]
    summary = {"grid_object_f1": float(best.object_f1), "grid_threshold": float(best.threshold),
               "grid_fppi": float(best.fppi), "grid_pd": float(best.pd),
               "grid_pixel_f1": float(best.dice), "grid_f1_gain": float(
                   best.object_f1 - results[fixed_threshold]["object"][PRIMARY_TOLERANCE]["object_f1"])}
    for row in pilot_fppi_points(points).itertuples():
        label = str(row.fppi_limit).replace(".", "_")
        summary[f"pd_at_fppi_le_{label}"] = float(row.pd) if row.available else None
    return summary


def evaluation_scope(run_output, split, checkpoint_id, thresholds, tolerances, frozen=None):
    if run_output is None:
        raise ValueError("Set an experiment run ID before publishing evaluation reports.")
    if split not in SPLIT_FOLDERS or not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("Provide a protocol evaluation split and a trained checkpoint ID.")
    frozen_path = run_output / "validation" / "operating_point.json"
    if frozen_path.is_file():
        recorded = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen is not None and recorded != frozen:
            raise ValueError("The supplied operating point differs from this run's recorded Validation selection.")
        frozen = recorded
    output = run_output / SPLIT_FOLDERS[split]
    if split != "Validation" or frozen is not None:
        frozen = operating_threshold(split, checkpoint_id, None, frozen)
    if frozen is not None and frozen["threshold"] not in thresholds:
        raise ValueError("The frozen operating threshold must be in the declared sweep grid.")
    return output, frozen, {"split": split, "checkpoint_id": checkpoint_id, "threshold_grid": list(thresholds),
                            "localization_tolerances_px": list(tolerances)}


def checked_frames(frames, split_ids, *, manifest_order=False):
    positions = {image_id: index for index, image_id in enumerate(split_ids)}
    seen = set()
    previous = -1
    for frame in frames:
        image_id = frame["image_id"]
        if image_id not in positions or image_id in seen:
            raise ValueError(f"Image ID {image_id!r} is duplicated or absent from this split.")
        if manifest_order and positions[image_id] <= previous:
            raise ValueError("Provide YOLO records in manifest order to preserve AP confidence ties.")
        seen.add(image_id)
        previous = positions[image_id]
        yield frame


def publish_object_evaluation(points, scope, frozen, title, output):
    point = operating_threshold(scope["split"], scope["checkpoint_id"], points, frozen)
    threshold = point["threshold"]
    summary = detection_report(points, threshold)
    if summary.tolerance_px.tolist() != sorted(scope["localization_tolerances_px"]):
        raise ValueError("The operating point requires exactly one result for each declared tolerance.")
    if scope["split"] == "Validation":
        path = output / "operating_point.json" if output is not None else None
        if path is None or not path.exists():
            publish_metadata(point, output, "operating_point")
        elif json.loads(path.read_text(encoding="utf-8")) != point:
            raise ValueError("The requested operating point differs from the recorded Validation selection.")
    publish_metadata({**scope, "operating_point": point}, output, "evaluation_metadata")
    plot_object_results(points, summary, threshold, title, output)
    return threshold


def detection_report(points, threshold):
    table = points.loc[points["threshold"] == threshold].sort_values("tolerance_px").copy()
    if table.empty:
        return table
    table["ground_truth_objects"] = table["tp"] + table["fn"]
    table["predicted_objects"] = table["tp"] + table["fp"]
    return table[["tolerance_px", "threshold", "ground_truth_objects", "predicted_objects", "tp", "fp", "fn",
                  "object_precision", "pd", "object_f1", "fppi", "mean_localization_error_px"]]


def plot_object_results(points, summary, threshold, title, output):
    publish_table(points, output, "object_threshold_points", show=False)
    publish_table(summary, output, "object_detection")
    primary = points.loc[points.tolerance_px == PRIMARY_TOLERANCE].sort_values("threshold", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, x, y, x_label, y_label, name in (
        (axes[0], "pd", "object_precision", "Probability of Detection", "Object Precision", "Object PR"),
        (axes[1], "fppi", "pd", "False positives / image", "Probability of Detection", "FROC"),
    ):
        axis.plot(primary[x], primary[y], "o-", markersize=3, label="Swept thresholds")
        selected = primary.loc[primary.threshold == threshold]
        if not selected.empty:
            axis.scatter(selected[x], selected[y], marker="D", color="black", label="Frozen operating point")
        axis.set(title=name, xlabel=x_label, ylabel=y_label, ylim=(-0.03, 1.03))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(f"{title} · object matching at 3 px")
    publish_figure(fig, output, "object_pr_froc")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, (name, label) in zip(axes.flat, COMMON_METRICS.items()):
        for tolerance, group in points.groupby("tolerance_px", sort=True):
            group = group.sort_values("threshold")
            axis.plot(group.threshold, group[name], "o-", markersize=2.5, label=f"{tolerance} px")
        axis.axvline(threshold, color="0.25", linestyle="--", label="Frozen threshold")
        axis.set(xlabel="Threshold", ylabel=label.removesuffix(" (3 px)"), xlim=(0, 1))
        if name != "fppi":
            axis.set_ylim(-0.03, 1.03)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{title} · threshold sweep")
    publish_figure(fig, output, "object_threshold_metrics")

    fig, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    positions = np.arange(len(summary))
    for offset, name in enumerate(("tp", "fp", "fn"), start=-1):
        axis.bar(positions + offset * 0.24, summary[name], 0.24, label=name.upper(), color=COLORS[name])
    axis.set(xticks=positions, xticklabels=summary.tolerance_px, xlabel="Localization tolerance (px)",
             ylabel="Object count", title=f"{title} · detections at threshold {threshold:.2f}")
    axis.legend()
    publish_figure(fig, output, "object_detection_counts")


def publish_pixel_pr(histogram, title, output):
    if histogram is None:
        return
    points, auc = histogram.curve()
    if points.empty:
        return
    publish_table(points, output, "pixel_pr_points", show=False)
    publish_table(pd.DataFrame([{"pr_auc": auc, "probability_bins": histogram.bins,
                                "ground_truth_foreground_pixels": int(histogram.foreground.sum())}]),
                  output, "pixel_pr_summary")
    if auc is None:
        return
    points = points.loc[(points.tp + points.fp).diff().fillna(points.tp + points.fp) > 0]
    fig, axis = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
    axis.plot(np.r_[0, points.recall], np.r_[1, points.precision])
    axis.set(xlabel="Foreground Recall", ylabel="Foreground Precision", xlim=(0, 1.02), ylim=(0, 1.02),
             title=f"{title} · pixel PR (AUC ≈ {auc:.4f})")
    axis.grid(alpha=0.25)
    publish_figure(fig, output, "pixel_pr")


def publish_box_report(metrics, postprocessing, title, output):
    curves = metrics["precision_recall"]
    publish_table(pd.DataFrame([{**{key: value for key, value in metrics.items() if key != "precision_recall"},
                                **postprocessing}]), output, "box_detection")
    areas = pd.DataFrame([{"iou_threshold": iou, "ap": curve["ap"]} for iou, curve in curves.items()])
    publish_table(areas, output, "box_ap_by_iou", show=False)
    plot_ious = (0.50, 0.75, 0.95)
    table = pd.concat([pd.DataFrame({"iou_threshold": iou, "score": curve["scores"], "tp": curve["tp"],
                                    "precision": curve["precision"], "recall": curve["recall"]})
                       for iou, curve in curves.items() if iou in plot_ious], ignore_index=True)
    publish_table(table, output, "box_pr_points", show=False)
    if table.empty or metrics["ap50"] is None:
        return
    fig, axis = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
    for iou in plot_ious:
        curve = curves[iou]
        axis.plot(curve["recall"], curve["precision"], ".-", markersize=3, label=f"IoU {iou:.2f} · AP {curve['ap']:.3f}")
    axis.set(xlabel="Box Recall", ylabel="Box Precision", xlim=(0, 1.02), ylim=(0, 1.02), title=f"{title} · box PR")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25)
    publish_figure(fig, output, "box_pr")


def segmentation_detections(frame, threshold, component_objects):
    probability, target, valid = segmentation_frame(frame)
    binary = valid & (probability >= threshold)
    centers, scores = component_objects(binary, probability)
    count, _, stats, target_centers = cv2.connectedComponentsWithStatsWithAlgorithm(
        np.ascontiguousarray(target, dtype=np.uint8), 8, cv2.CV_32S, cv2.CCL_SAUF
    )
    return {"centers": centers, "scores": scores, "probability": probability, "binary": binary, "valid_mask": valid}, {
        "centers": target_centers[1:count], "areas": stats[1:count, cv2.CC_STAT_AREA], "mask": target,
    }


def at_box_threshold(prediction, threshold):
    keep = prediction["scores"] >= threshold
    return {name: prediction[name][keep] for name in ("centers", "scores", "boxes")}


def eda_target_context(path, train_ids):
    if not path.is_file():
        return {}, {}, {}
    targets = pd.read_csv(path, dtype={"stem": str})
    train = targets.loc[targets["split"].eq("train") & targets["stem"].isin(train_ids)]
    bins, provenance = {}, {}
    for name in ("scr", "local_contrast"):
        values = train.loc[np.isfinite(train[name]), name]
        if len(values):
            bins[name] = np.unique(values.quantile([0.25, 0.5, 0.75]).to_numpy()).tolist()
        provenance[name] = {"interior_edges": bins.get(name), "train_targets": len(values),
                            "train_source": "01_EDA sample_targets.csv intersected with finalized Train IDs",
                            "quantiles": [0.25, 0.50, 0.75], "outer_edges": ["-inf", "inf"],
                            "interval_closed": "left"}
    cached = {(row["stem"], row["component"]): row for row in targets.to_dict(orient="records")}
    return cached, bins, provenance


class DetectionAnalysis:
    """Retain per-target and per-FP records, and at most three example frames."""

    def __init__(self, match_objects, characteristics=None, *, tolerance=PRIMARY_TOLERANCE):
        self.match_objects = match_objects
        self.tolerance = tolerance
        self.characteristics = {} if characteristics is None else characteristics
        self.images, self.targets, self.false_positives = [], [], []
        self.examples = {}

    def update(self, image_id, prediction, target, characteristics=None):
        predicted, truth = prediction["centers"], target["centers"]
        if len(target["areas"]) != len(truth):
            raise ValueError("Provide one canonical mask area per ground-truth center.")
        matches = self.match_objects(predicted, truth, self.tolerance)
        by_target = {g: distance for _, g, distance in matches}
        matched_predictions = {p for p, _, _ in matches}
        missing = [g for g in range(len(truth)) if g not in by_target]
        false_positives = [p for p in range(len(predicted)) if p not in matched_predictions]
        self.images.append({"image_id": image_id, "ground_truth_objects": len(truth),
                            "tp": len(matches), "fp": len(false_positives), "fn": len(missing)})
        for index, ((x, y), area) in enumerate(zip(truth, target["areas"])):
            cached = self.characteristics.get((image_id, index + 1), {})
            if cached and (cached["area"] != area or not np.allclose(
                    [cached["center_x"], cached["center_y"]], [x, y], rtol=0, atol=0.001)):
                cached = {}
            supplied = {} if characteristics is None else characteristics.get(index + 1, {})
            self.targets.append({"image_id": image_id, "component": index + 1, "x_px": x, "y_px": y,
                                 "area_px": int(area), "matched": index in by_target,
                                 "localization_error_px": by_target.get(index),
                                 **{name: supplied.get(name, cached.get(name, np.nan)) for name in ("scr", "local_contrast")}})
        for index in false_positives:
            x, y = predicted[index]
            self.false_positives.append({"image_id": image_id, "x_px": x, "y_px": y,
                                         "confidence": prediction["scores"][index]})

        focus = {}
        if matches and not missing and not false_positives:
            focus["successful"] = truth[matches[0][1]]
        if false_positives:
            focus["false_positive"] = truth[matches[0][1]] if matches else (
                truth[0] if len(truth) else predicted[false_positives[0]])
        if missing:
            focus["missed_target"] = truth[missing[0]]
        for category, center in focus.items():
            if category not in self.examples or image_id < self.examples[category]["image_id"]:
                self.examples[category] = {"image_id": image_id, "center": center, "prediction": prediction,
                                           "target": target, "matches": matches, "fp": false_positives, "fn": missing}


def subgroup_results(targets, bins):
    area = targets["area_px"]
    selections = {
        "area_px": {"1–4 px": area.between(1, 4), "5–8 px": area.between(5, 8),
                    "9–16 px": area.between(9, 16), "≥17 px": area.ge(17)},
        "small_target_area_px": {"1 px": area.eq(1), "2–4 px": area.between(2, 4)},
    }
    for name in ("scr", "local_contrast"):
        values = pd.to_numeric(targets[name])
        finite = np.isfinite(values)
        edges = [-np.inf, *bins.get(name, []), np.inf]
        groups = {}
        if name in bins:
            for index, (left, right) in enumerate(zip(edges, edges[1:]), start=1):
                label = f"{index}. [{left:.4g}, {right:.4g})"
                groups[label] = finite & values.ge(left) & values.lt(right)
        groups["Missing"] = ~finite
        if name not in bins:
            groups["Unbinned (Train boundaries unavailable)"] = finite
        selections[name] = groups
    rows = []
    for characteristic, groups in selections.items():
        for label, selected in groups.items():
            total = int(selected.sum())
            matched = int(targets.loc[selected, "matched"].sum())
            rows.append({"characteristic": characteristic, "group": label, "ground_truth_objects": total,
                         "matched_objects": matched, "pd": matched / total if total else None})
    return pd.DataFrame(rows)


def publish_research_analysis(analysis, bins, provenance, title, output):
    images = pd.DataFrame(analysis.images)
    if images.empty:
        return
    targets = pd.DataFrame(analysis.targets, columns=("image_id", "component", "x_px", "y_px", "area_px", "matched",
                                                      "localization_error_px", "scr", "local_contrast"))
    fp = pd.DataFrame(analysis.false_positives)
    publish_table(images, output, "object_counts_by_image", show=False)
    publish_table(targets, output, "target_outcomes", show=False)
    publish_table(fp, output, "false_positive_locations", show=False)
    subgroup = subgroup_results(targets, bins)
    if provenance:
        publish_metadata(provenance, output, "target_bin_provenance")
    publish_table(subgroup, output, "target_subgroups")
    panels = [("area_px", "Target area"), ("small_target_area_px", "Single-pixel and tiny targets"),
              ("scr", "Signal-to-clutter ratio"), ("local_contrast", "Local contrast")]
    if not targets.empty:
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
        for axis, (key, label) in zip(axes.flat, panels):
            subset = subgroup.loc[subgroup.characteristic == key]
            ticks = np.arange(len(subset))
            has_targets = subset.ground_truth_objects.gt(0)
            axis.bar(ticks[has_targets], subset.loc[has_targets, "pd"], color=COLORS["tp"])
            axis.set(xticks=ticks, xticklabels=[f"{group}\n(n={n})" for group, n in
                     zip(subset.group, subset.ground_truth_objects)], ylabel="Probability of Detection", title=label,
                     ylim=(0, 1.03))
            axis.tick_params(axis="x", labelsize=8, rotation=12)
        fig.suptitle(f"{title} · target subgroups at {analysis.tolerance} px")
        publish_figure(fig, output, "target_subgroup_pd")

    fp_summary = images.assign(has_ground_truth=images.ground_truth_objects.gt(0)).groupby("has_ground_truth")["fp"].agg(
        images="size", false_positives="sum", images_with_fp=lambda counts: counts.gt(0).sum()
    ).reset_index()
    fp_summary["fppi"] = fp_summary.false_positives / fp_summary.images
    publish_table(fp_summary, output, "false_positive_summary")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    counts = images.fp.value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color=COLORS["fp"])
    axes[0].set(xlabel="False positives per image", ylabel="Images", title="False positives by image")
    if fp.empty:
        axes[1].text(0.5, 0.5, "No false positives", ha="center", transform=axes[1].transAxes)
    else:
        axes[1].hist(fp.confidence, bins=np.linspace(0, 1, 21), color=COLORS["fp"])
    axes[1].set(xlabel="False positive confidence", ylabel="Detections", xlim=(0, 1), title="Confidence distribution")
    fig.suptitle(f"{title} · unmatched predictions at {analysis.tolerance} px")
    publish_figure(fig, output, "false_positive_analysis")

    distances = targets.localization_error_px.dropna().astype(float)
    if not distances.empty:
        fig, axis = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
        axis.hist(distances, bins=np.linspace(0, analysis.tolerance, 13), color=COLORS["tp"])
        axis.set(xlabel="Center distance (px)", ylabel="Matched objects", xlim=(0, analysis.tolerance),
                 title=f"{title} · localization error (n={len(distances)})")
        publish_figure(fig, output, "localization_error")


def _example_axes(image, columns, center, radius, titles):
    fig, axes = plt.subplots(2, columns, figsize=(3.1 * columns, 6), layout="constrained")
    height, width = image.shape
    x, y = center
    for row, group in enumerate(axes):
        for axis, title in zip(group, titles):
            axis.set_title(title if row == 0 else f"{title} · detail", fontsize=10)
            axis.set_xticks([])
            axis.set_yticks([])
            if row:
                axis.set_xlim(max(-0.5, x - radius - 0.5), min(width - 0.5, x + radius + 0.5))
                axis.set_ylim(min(height - 0.5, y + radius + 0.5), max(-0.5, y - radius - 0.5))
    return fig, axes


def plot_segmentation_example(image, example, radius):
    prediction, target = example["prediction"], example["target"]["mask"]
    if image.shape != target.shape:
        raise ValueError("The qualitative image must have the original mask dimensions.")
    binary, valid = prediction["binary"], prediction["valid_mask"]
    errors = np.zeros((*target.shape, 3), dtype=np.float32)
    overlay = np.zeros((*target.shape, 4), dtype=np.float32)
    from_colors = {"tp": binary & target, "fp": binary & ~target, "fn": target & ~binary}
    for name, pixels in from_colors.items():
        rgb = [int(COLORS[name][start:start + 2], 16) / 255 for start in (1, 3, 5)]
        errors[pixels] = rgb
        overlay[pixels] = [*rgb, 0.68]
    fig, axes = _example_axes(image, 6, example["center"], radius,
                             ("Infrared", "Ground truth", "Probability", "Binary mask", "Overlay", "Pixel errors"))
    probability = np.ma.array(prediction["probability"], mask=~valid)
    for raw, truth, scores, mask, combined, error in axes:
        for axis in (raw, combined):
            axis.imshow(image, cmap="gray", interpolation="nearest")
        truth.imshow(target, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        scale = scores.imshow(probability, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        mask.imshow(binary, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        combined.imshow(overlay, interpolation="nearest")
        error.imshow(errors, interpolation="nearest")
    fig.colorbar(scale, ax=list(axes[:, 2]), shrink=0.65, label="Probability")
    return fig


def plot_box_example(image, example, radius):
    prediction, target = example["prediction"], example["target"]
    fig, axes = _example_axes(image, 3, example["center"], radius,
                             ("Infrared", "Ground-truth boxes", "Detections and center matches"))

    def draw(axis, box, center, color, marker):
        x0, y0, x1, y1 = box
        axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, linewidth=1.4, edgecolor=color))
        axis.plot(*center, marker=marker, color=color, markerfacecolor="none", markersize=5, linestyle="none")

    annotation_background = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1}
    for raw, truth, detections in axes:
        for axis in (raw, truth, detections):
            axis.imshow(image, cmap="gray", interpolation="nearest")
        for index, (box, center) in enumerate(zip(target["boxes"], target["centers"])):
            draw(truth, box, center, COLORS["gt"], "+")
            if index in example["fn"]:
                draw(detections, box, center, COLORS["fn"], "+")
            else:
                detections.plot(*center, marker="+", color=COLORS["gt"], markersize=5, linestyle="none")
        for index, (box, center, score) in enumerate(zip(prediction["boxes"], prediction["centers"], prediction["scores"])):
            color = COLORS["fp"] if index in example["fp"] else COLORS["tp"]
            draw(detections, box, center, color, "o")
            detections.annotate(f"{score:.2f}", (box[0], box[1]), xytext=(0, 3), textcoords="offset points",
                                fontsize=7, color=color, bbox=annotation_background, annotation_clip=True)
        for pred, gt, distance in example["matches"]:
            start, end = target["centers"][gt], prediction["centers"][pred]
            detections.plot(*np.array([start, end]).T, color=COLORS["tp"], linewidth=1.1)
            detections.annotate(f"{distance:.2f} px", (start + end) / 2, xytext=(4, -6),
                                textcoords="offset points", fontsize=7, color=COLORS["tp"],
                                bbox=annotation_background, annotation_clip=True)
    return fig


def publish_examples(analysis, load_image, threshold, title, output, *, kind, radius=12):
    if load_image is None:
        print("Qualitative figures skipped. Supply an original-image loader by record ID.")
        return
    rows = []
    for category, example in sorted(analysis.examples.items()):
        image_id = example["image_id"]
        image = np.asarray(load_image(image_id))
        if image.ndim != 2 or not image.size:
            raise ValueError("Provide an original-resolution single-channel image.")
        plot = plot_segmentation_example if kind == "segmentation" else plot_box_example
        fig = plot(image, example, radius)
        tp, fp, fn = len(example["matches"]), len(example["fp"]), len(example["fn"])
        local_f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        fig.suptitle(f"{title} · {image_id} · {category.replace('_', ' ')} · threshold {threshold:.2f}\n"
                     f"Object F1 ({analysis.tolerance} px) {local_f1:.3f} · TP {tp} · FP {fp} · FN {fn}")
        labels = {"tp": "TP", "fp": "FP", "fn": "FN"}
        if kind == "detection":
            labels["gt"] = "GT center / box"
        handles = [Line2D([], [], color=COLORS[name], linewidth=3, label=label) for name, label in labels.items()]
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=8)
        publish_figure(fig, output, f"example_{category}")
        rows.append({"image_id": image_id, "category": category, "threshold": threshold,
                     "tolerance_px": analysis.tolerance, "tp": tp, "fp": fp, "fn": fn,
                     "object_f1": local_f1, "zoom_x_px": example["center"][0], "zoom_y_px": example["center"][1]})
    publish_table(pd.DataFrame(rows), output, "qualitative_examples")


EFFICIENCY_UNITS = {
    "total_parameters": "parameters", "trainable_parameters": "parameters", "gflops": "GFLOPs / forward",
    "checkpoint_size_bytes": "bytes", "inference_latency_ms": "ms / image", "fps": "images / s",
    "inference_peak_allocated_mib": "MiB", "inference_peak_reserved_mib": "MiB",
    "training_peak_allocated_mib": "MiB", "training_peak_reserved_mib": "MiB",
    "training_time_per_epoch_s": "s / epoch", "preprocessing_time_s": "s",
}


def efficiency_report(total, trainable, measurements=None):
    measurements = {} if measurements is None else measurements
    profiling_units = {name: unit for name, unit in EFFICIENCY_UNITS.items() if not name.endswith("parameters")}
    if set(measurements) - profiling_units.keys():
        raise ValueError("Unknown efficiency measurement names.")
    verified = {"total_parameters": total, "trainable_parameters": trainable}
    rows = []
    for name, unit in EFFICIENCY_UNITS.items():
        records = measurements.get(name, [])
        if isinstance(records, dict):
            records = [records]
        if name in verified and verified[name] is not None:
            records = [{"value": verified[name], "conditions": "Implementation parameter count"}]
        if not records:
            rows.append({"metric": name, "value": None, "unit": unit, "conditions": "", "status": "Pending"})
        for record in records:
            if not math.isfinite(record["value"]) or record["value"] < 0 or not record.get("conditions"):
                raise ValueError(f"Supply a measured nonnegative {name} value and its measurement conditions.")
            rows.append({"metric": name, "unit": unit, "value": record["value"], "conditions": record["conditions"],
                         "status": "Verified" if name in verified else "Measured"})
    return pd.DataFrame(rows)


def read_efficiency(output):
    if output is None or not (output / "efficiency_measurements.json").is_file():
        return {}
    return json.loads((output / "efficiency_measurements.json").read_text(encoding="utf-8"))
