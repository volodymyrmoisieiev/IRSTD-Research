"""Rebuild revision 5 from the frozen public Official Test exports on CPU."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
import zlib


ROOT = Path(__file__).resolve().parents[2]
SOURCE_COMMIT = "8120d0973ff61a0a29ba2c63773afddee174b8af"
AUDITED_CSV = {
    "runtime_metrics.csv": "3f427cb3be09ac8900fc41e7c468189b4987114fe7d5f346c00b44e2753c3318",
    "full_test_metrics.csv": "9a838440cc6983efa7e26e8c88b5bfeb5227b4f4e6be764b3deef4eaf7c45fe6",
}
SCHEMA = "irstd.computational_efficiency.v1"
METRICS = "computational_efficiency_metrics"
FRAMES, TARGETS, CALIBRATION_FRAMES, PANEL_FRAMES = 8130, 8341, 716, 46
MIB = 2**20
ROUND_OFF_MS = 1e-9
# Keep the revision 4 colors. Short codes distinguish epochs at the same cost.
MODELS = {
    "unet-e12": ("U-Net E12", "U12", "unet", "#0072B2"),
    "dnanet-e10": ("DNANet E10", "D10", "dnanet", "#00875F"),
    "dnanet-e12": ("DNANet E12", "D12", "dnanet", "#00875F"),
    "segformer_imagenet-e12": ("SegFormer ImageNet E12", "S12", "segformer", "#7A3E9D"),
    "yolo_scratch-e11": ("YOLO Scratch E11", "YS11", "yolo", "#B45C00"),
    "yolo_scratch-e12": ("YOLO Scratch E12", "YS12", "yolo", "#B45C00"),
    "yolo_coco-e08": ("YOLO COCO E08", "YC08", "yolo", "#C43B52"),
    "yolo_coco-e12": ("YOLO COCO E12", "YC12", "yolo", "#C43B52"),
}
PHASES = {"pre": "pre_s", "model": "model_s", "post": "post_s", "end_to_end": "end_to_end_s"}
STATS = ("mean", "median", "p95")
FRONTIERS = {
    "f1_vs_model_mean": ("model_mean_ms",),
    "f1_vs_end_to_end_mean": ("end_to_end_mean_ms",),
    "f1_vs_peak_allocated": ("peak_allocated_bytes",),
    "f1_vs_parameters": ("parameters",),
    "f1_vs_e2e_allocated_parameters": ("end_to_end_mean_ms", "peak_allocated_bytes", "parameters"),
}
BASELINE = "segformer_imagenet-e12"
RATIO_FIELDS = ("model_mean_ms", "end_to_end_mean_ms", "model_images_per_s",
                "end_to_end_images_per_s", "peak_allocated_bytes", "peak_reserved_bytes",
                "parameters", "checkpoint_bytes")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value):
    # Canonical representation used by e01_full_protocol.fingerprint.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
            f"Missing or duplicate CSV columns in {path.name}")
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_csv(path, typed_rows):
    columns = set().union(*(row.keys() for row in typed_rows))
    expected = [{field: "" if row.get(field) is None else str(row[field])
                 for field in columns} for row in typed_rows]
    require(read_csv(path) == expected, f"CSV/JSON mismatch in {path.name}")


def checkpoint_index(rows, key):
    result = {}
    for row in rows:
        checkpoint = row[key]
        require(checkpoint not in result, f"Duplicate checkpoint: {checkpoint}")
        result[checkpoint] = row
    require(result.keys() == MODELS.keys(), "Unexpected checkpoint roster")
    return result


def close(actual, expected, name):
    require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15), f"Inconsistent {name}")


def load_inputs(source):
    base = source / "results/final_test"
    final_names = (*AUDITED_CSV, "runtime_metrics.json", "full_test_metrics.json",
                   "frozen_configuration.json", "dataset_manifest.json", "frozen_operating_points.json",
                   "checkpoint_provenance.json", "completed_runs.json", "test_release_request.json",
                   "development_decision.json")
    release_path = "release/v1.0.0/checkpoints.json"
    repro_path = "repro/provenance.json"
    names = [*(f"results/final_test/{name}" for name in final_names), release_path, repro_path]
    checksums = dict(line.split("  ", 1)[::-1] for line in
                     (source / "repro/SHA256SUMS").read_text(encoding="utf-8").splitlines() if line)
    hashes = {name: sha256(source / name) for name in names}
    require(all(hashes[name] == checksums.get(name) for name in names), "Public input SHA-256 mismatch")
    for name, digest in AUDITED_CSV.items():
        require(hashes[f"results/final_test/{name}"] == digest, f"Audit digest mismatch: {name}")

    config = read_json(base / "frozen_configuration.json")
    data = read_json(base / "dataset_manifest.json")
    receipts = read_json(base / "completed_runs.json")
    operating = read_json(base / "frozen_operating_points.json")
    request = read_json(base / "test_release_request.json")
    decision = read_json(base / "development_decision.json")
    repro = read_json(source / repro_path)
    stages = receipts["receipts"]
    configuration = fingerprint(config)
    release = fingerprint({k: v for k, v in request.items() if k != "release_sha256"})
    require(configuration == repro["official_configuration_sha256"]
            == receipts["configuration_sha256"] == request["configuration_sha256"]
            and release == receipts["release_sha256"] == request["release_sha256"] == decision["release_sha256"]
            and decision["decision"].strip() and request["frozen_thresholds_sha256"] == fingerprint(operating)
            and request["holdout_receipts"] == stages["holdout"], "Invalid test release chain")
    require(stages.keys() == {"calibration", "holdout", "test"} and operating.keys() == MODELS.keys()
            and all(stage.keys() == MODELS.keys() for stage in stages.values()), "Invalid receipt coverage")
    receipt_hashes = [v for stage in stages.values() for v in stage.values()]
    require(len(set(receipt_hashes)) == len(receipt_hashes)
            and all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest in receipt_hashes),
            "Invalid or duplicate receipt digest")

    require(data == config["dataset"] and data["roles"]["official_test"]["frames"] == FRAMES
            and data["roles"]["official_test"]["targets"] == TARGETS
            and data["roles"]["full_calibration"]["frames"] == CALIBRATION_FRAMES
            and data["roles"]["full_holdout"]["frames"] == CALIBRATION_FRAMES
            and config["evaluation"]["primary_tolerance_px"] == 3
            and 1.0 in config["evaluation"]["policy"]["fppi_caps"], "Unexpected frozen study design")
    require(config["inference_batch"] == 1 and config["runtime"]["gpu"] == "NVIDIA L4"
            and config["runtime"]["precision"] == "FP32"
            and config["runtime"]["deterministic_algorithms"] is True
            and config["runtime"]["tf32"] is False, "Unexpected benchmark environment")
    benchmark = config["benchmark"]
    require(benchmark["enabled"] and len(set(benchmark["bench_keys"])) == len(benchmark["bench_keys"])
            == PANEL_FRAMES and benchmark["warmup_per_shape"] == 10, "Unexpected Train panel")

    roster = checkpoint_index(config["checkpoints"], "id")
    provenance = checkpoint_index(read_json(base / "checkpoint_provenance.json"), "id")
    release_roster = checkpoint_index(read_json(source / release_path)["checkpoints"], "id")
    require(repro["checkpoint_sha256"].keys() == MODELS.keys(), "Wrong reproducibility roster")
    for key, state in roster.items():
        require(state == provenance[key] and all(release_roster[key][k] == v for k, v in state.items())
                and state["sha256"] == repro["checkpoint_sha256"][key]
                and re.fullmatch(r"[a-f0-9]{64}", state["sha256"])
                and state["architecture"] == MODELS[key][2],
                f"Checkpoint provenance mismatch: {key}")

    runtime = read_json(base / "runtime_metrics.json")
    quality = read_json(base / "full_test_metrics.json")
    verify_csv(base / "runtime_metrics.csv", runtime)
    verify_csv(base / "full_test_metrics.csv", quality)
    require(len(runtime) == 3 * len(MODELS)
            and {(row["checkpoint"], row["stage"]) for row in runtime}
            == {(key, stage) for key in MODELS for stage in stages}, "Duplicate or missing runtime records")
    timings = checkpoint_index((r for r in runtime if r["stage"] == "test"), "checkpoint")
    panel = checkpoint_index((r for r in runtime if r["stage"] == "calibration"), "checkpoint")
    require(all(r["forward_passes"] == CALIBRATION_FRAMES and r["warmup_per_original_shape"] == 10
                and r["batch_size"] == 1 and r["precision"] == "FP32" and r["file_io_included"] is False
                and all(r[f"{prefix}_samples"] == PANEL_FRAMES for prefix in PHASES.values())
                for r in panel.values()), "Calibration export no longer matches the two audited workloads")
    scores = checkpoint_index((r for r in quality if r["split"] == "official_test"
                               and r.get("fppi_cap") == 1.0 and r.get("tolerance_px") == 3), "checkpoint")
    rows = []
    for key, (label, _, architecture, _) in MODELS.items():
        state, timing, score = roster[key], timings[key], scores[key]
        frozen = operating[key]["thresholds"]["1.00"]
        point = frozen["calibration_point"]
        require(stages["calibration"][key] == operating[key]["calibration_receipt_sha256"]
                and frozen["reason"] is None and score["threshold"] == frozen["threshold"] == point["threshold"]
                and point["images"] == CALIBRATION_FRAMES and point["tolerance_px"] == 3
                and point["tp"] > 0 and 0 <= point["fppi"] <= 1,
                f"Frozen operating point mismatch: {key}")
        rows.append(normalize(key, label, architecture, state, timing, score))

    require(len({r["checkpoint_sha256"] for r in rows}) == len(MODELS), "Duplicate weight digest")
    for architecture in {m[2] for m in MODELS.values()}:
        require(len({(r["parameters"], r["trainable_parameters"]) for r in rows
                     if r["architecture"] == architecture}) == 1, "Inconsistent architecture parameter counts")
    return rows, config, hashes, configuration


def normalize(key, label, architecture, state, timing, score):
    require(timing["forward_passes"] == score["images"] == FRAMES and score["status"] == "measured",
            f"Wrong measurement status or frame count: {key}")
    tp, fp, fn = (score[k] for k in ("tp", "fp", "fn"))
    require(all(type(n) is int and n >= 0 for n in (tp, fp, fn)) and tp > 0 and tp + fn == TARGETS,
            f"Invalid Official Test support: {key}")
    for field, expected in (("object_precision", tp / (tp + fp)), ("pd", tp / (tp + fn)),
                            ("object_f1", 2 * tp / (2 * tp + fp + fn)), ("fppi", fp / FRAMES)):
        close(score[field], expected, f"{key} {field}")
    require(0 <= score["threshold"] <= 1 and 0 <= score["fppi"] <= 1 and score["cap_exceeded"] is False,
            f"Invalid operating-point result: {key}")
    row = {"checkpoint": key, "label": label, "architecture": architecture, "epoch": state["epoch"],
           "runtime_stage": "test", "quality_split": "official_test", "frames": FRAMES,
           "tolerance_px": 3, "calibration_fppi_cap": 1.0, "frozen_threshold": score["threshold"],
           "tp": tp, "fp": fp, "fn": fn, "object_precision": score["object_precision"],
           "object_recall": score["pd"], "object_f1": score["object_f1"], "fppi": score["fppi"],
           "parameters": timing["parameters"], "trainable_parameters": timing["parameters_trainable_by_definition"],
           "checkpoint_sha256": state["sha256"], "segformer_bn8_buffers_sha256": timing["segformer_bn8_buffers_sha256"]}
    bn8 = row["segformer_bn8_buffers_sha256"]
    require((architecture == "segformer" and isinstance(bn8, str) and re.fullmatch(r"[a-f0-9]{64}", bn8))
            or (architecture != "segformer" and bn8 is None), f"Invalid BN8 identity: {key}")
    require(type(row["parameters"]) is int and type(row["trainable_parameters"]) is int
            and 0 < row["trainable_parameters"] <= row["parameters"]
            and timing["checkpoint_bytes"] == state["bytes"]
            and 0 < timing["peak_allocated_bytes"] <= timing["peak_reserved_bytes"],
            f"Invalid resource counters: {key}")
    for field in ("checkpoint", "peak_allocated", "peak_reserved"):
        nbytes = timing[f"{field}_bytes"]
        require(type(nbytes) is int and nbytes > 0, f"Expected positive bytes: {key} {field}")
        row[f"{field}_bytes"] = nbytes
        row[f"{field}_mib"] = nbytes / MIB
    for phase, prefix in PHASES.items():
        require(timing[f"{prefix}_samples"] == FRAMES, f"Wrong timer sample count: {key}/{phase}")
        for statistic in STATS:
            value = timing[f"{prefix}_{statistic}_ms"]
            require(math.isfinite(value) and value > 0, f"Invalid latency: {key}/{phase}/{statistic}")
            row[f"{phase}_{statistic}_ms"] = value
        require(row[f"{phase}_median_ms"] <= row[f"{phase}_p95_ms"], f"Unordered quantiles: {key}/{phase}")
        fps = timing[f"{prefix}_images_per_s"]
        close(fps, 1000 / row[f"{phase}_mean_ms"], f"{key}/{phase} FPS")
        if phase in ("model", "end_to_end"):
            row[f"{phase}_images_per_s"] = fps
    require(timing["flops"] is None and timing["macs"] is None, f"Unvalidated FLOPs/MACs: {key}")
    return row | {"flops": None, "macs": None}


def latency_breakdown(rows):
    result = []
    for r in rows:
        phase_means = {f"{phase}_mean_ms": r[f"{phase}_mean_ms"] for phase in ("pre", "model", "post")}
        total = r["end_to_end_mean_ms"]
        components = math.fsum(phase_means.values())
        residual = total - components
        status = "roundoff" if abs(residual) <= ROUND_OFF_MS else "timer_overhead"
        require(residual >= -ROUND_OFF_MS, f"Component sum exceeds E2E for {r['checkpoint']}")
        shares = {f"{p}_pct_e2e": ms * 100 / total for p, ms in zip(("pre", "model", "post"), phase_means.values())}
        result.append({"checkpoint": r["checkpoint"], **phase_means, "stage_sum_mean_ms": components,
                       "end_to_end_mean_ms": total, "residual_mean_ms": residual, **shares,
                       "residual_pct_e2e": residual * 100 / total, "residual_status": status})
    return result


def tradeoffs(rows):
    base = next(r for r in rows if r["checkpoint"] == BASELINE)
    result = []
    for row in rows:
        result.append({"checkpoint": row["checkpoint"], "baseline_checkpoint": BASELINE,
                       "object_f1": row["object_f1"], "object_f1_delta_percentage_points":
                           100 * (row["object_f1"] - base["object_f1"]),
                       **{field: row[field] for field in ("model_mean_ms", "end_to_end_mean_ms",
                                                         "peak_allocated_mib", "parameters")},
                       **{f"{field}_ratio_to_baseline": row[field] / base[field] for field in RATIO_FIELDS}})
    return result


def dominance(points):
    # Each vector is in minimization form. Negation preserves original F1 precision.
    return [[i for i, a in enumerate(points) if a != b and all(x <= y for x, y in zip(a, b))]
            for b in points]


def pareto_analysis(rows):
    require(dominance([(1, 1), (1, 1), (1, 1 + 1e-14), (0, 2)]) == [[], [], [0, 1], []],
            "Pareto tie / close-value / incomparable fixture failed")
    result = []
    for name, costs in FRONTIERS.items():
        points = [(-r["object_f1"], *(r[metric] for metric in costs)) for r in rows]
        witnesses = dominance(points)
        # Independently intersect the per-criterion weak sets and union the strict sets.
        for j, target in enumerate(points):
            weak = [{i for i, v in enumerate(axis) if v <= bound} for axis, bound in zip(zip(*points), target)]
            strict = [{i for i, v in enumerate(axis) if v < bound} for axis, bound in zip(zip(*points), target)]
            require(set(witnesses[j]) == set.intersection(*weak) & set.union(*strict),
                    f"Pareto cross-check failed: {name}")
            row = rows[j]
            result.append({"frontier": name, "checkpoint": row["checkpoint"], "object_f1": row["object_f1"],
                           "model_mean_ms": row["model_mean_ms"], "end_to_end_mean_ms": row["end_to_end_mean_ms"],
                           "peak_allocated_bytes": row["peak_allocated_bytes"], "parameters": row["parameters"],
                           "nondominated": not witnesses[j], "dominator_count": len(witnesses[j]),
                           "dominated_by": "|".join(rows[i]["checkpoint"] for i in witnesses[j])})
    return result


def benchmark_protocol(config, hashes, configuration):
    return {
        "schema": SCHEMA,
        "source_commit": SOURCE_COMMIT,
        "input_files_sha256": hashes,
        "official_configuration_sha256": configuration,
        "official_test": {
            "dataset": "IRDST-real", "runtime_stage": "test", "quality_split": "official_test",
            "frames_per_checkpoint": FRAMES, "objects_per_checkpoint": TARGETS, "checkpoints": len(MODELS),
            "measurement_sessions": 1, "session_count_evidence": "Audited historical session records",
            "batch_size": 1, "sequential": True, "separate_shape_warmup": 0,
            "runtime": config["runtime"], "random_seed": config["random_seed"], "cudnn_benchmark": False,
            "file_io_and_decode_included": False, "preprocessing": config["preprocessing"],
            "width_height_frames": {"720x480": 7938, "934x696": 124, "992x742": 68},
            "width_height_after_padding": ["736x480", "960x704", "992x768"],
        },
        "quality": {
            "status": "measured", "object_matching_tolerance_px": 3, "calibration_fppi_cap": 1.0,
            "threshold_source": "frozen_operating_points.json", "retuned_on_test": False,
            "calibration_selection": config["evaluation"]["selection"],
        },
        "development_workloads": {
            "train_panel_during_calibration": {
                "role": "full_train", "timing_samples": PANEL_FRAMES,
                "width_height_frames": {"720x480": 32, "934x696": 3, "992x742": 11},
                "excluded_warmups_per_shape": 10, "excluded_warmups_total": 30,
                "public_calibration_row_fields": "Per-phase timing and peak CUDA memory",
            },
            "calibration_pass": {
                "role": "full_calibration", "frames": CALIBRATION_FRAMES,
                "public_calibration_row_fields": "Forward passes, wall time and evaluation/record time",
                "separate_timing_and_peaks": "Available in historical private score records",
            },
            "development_holdout": {"role": "full_holdout", "frames": CALIBRATION_FRAMES},
        },
        "definitions": {
            "pre": "Decoded host uint8 image to GPU tensor, CUDA synchronized",
            "model": "Host-timed model(inputs), including native forward operations and CUDA synchronization",
            "post": "Model output to segmentation probability map or filtered detector candidates, CUDA synchronized",
            "end_to_end": "Decoded host image to returned postprocess output; excludes file I/O, decode, "
                          "final operating threshold, object matching and metric or prediction recording",
            "latency": "Milliseconds per frame; mean, median and 95th percentile of individual intervals",
            "images_per_s": "Number of intervals divided by their sum in seconds; 1000 / mean milliseconds",
            "component_share": "Mean phase time / measured E2E mean, expressed as percent",
            "residual": "Measured E2E mean minus the sum of the three phase means",
            "residual_roundoff_tolerance_ms": ROUND_OFF_MS,
            "peak_allocated": "PyTorch maximum allocated bytes after reset, with weights on GPU",
            "peak_reserved": "PyTorch maximum reserved bytes after reset, including allocator cache",
            "checkpoint_bytes": "Serialized training artifact size, including training state",
            "bytes_per_mib": MIB,
            "trainable_parameters": "Parameter elements with requires_grad=True when loaded for evaluation",
            "flops_macs": "Unavailable; the four architectures have no common validated operation counter",
        },
        "pareto": {
            "maximize": "object_f1", "minimize_by_frontier": FRONTIERS,
            "dominance": "A is weakly preferred on all objectives and strictly preferred on at least one",
            "comparison": "Original exported numeric values, with exact integer counts and bytes; "
                          "equal objectives are ties, with no rounding or epsilon applied",
            "scope": "Eight accepted checkpoints under the measured conditions",
        },
    }


def render_figures(directory, rows, breakdown, pareto):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image

    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.labelcolor": "#253748", "text.color": "#1B2733", "grid.color": "#DCE4EB",
        "svg.hashsalt": "irstd-revision-05", "svg.fonttype": "none",
    })
    labels = [r["label"] for r in rows]
    colors = [MODELS[r["checkpoint"]][3] for r in rows]
    y = list(range(len(rows)))
    disk_metrics = read_csv(directory / f"{METRICS}.csv")
    disk_breakdown = read_csv(directory / "latency_breakdown.csv")
    disk_pareto = read_csv(directory / "pareto_analysis.csv")
    files = []
    checked_artists = set()
    verified_points = 0

    def check_artist(artist, actual, expected, gid):
        nonlocal verified_points
        require(tuple(actual) == tuple(expected), f"Plot data mismatch: {gid}")
        require(gid not in checked_artists, f"Duplicate plot artist ID: {gid}")
        artist.set_gid(gid)
        checked_artists.add(gid)
        verified_points += len(expected) if isinstance(expected, list) else 1

    def canvas(title, panels=1, height=4.8):
        fig, axes = plt.subplots(1, panels, figsize=(10.4 if panels == 1 else 13.8, height),
                                 sharey=True, layout="constrained", squeeze=False)
        fig.suptitle(f"{title}\nIRDST-real Official Test · 8,130 frames per checkpoint · NVIDIA L4",
                     fontsize=13, fontweight="bold")
        for ax in axes[0]:
            ax.set_yticks(y, labels)
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.grid(axis="x", linewidth=0.7)
            ax.tick_params(axis="y", length=0)
        return fig, axes[0]

    def save(fig, stem):
        target = directory / stem
        fig.savefig(target.with_suffix(".png"), dpi=300, facecolor="white", metadata={"Title": stem})
        fig.savefig(target.with_suffix(".svg"), facecolor="white", metadata={"Title": stem, "Date": None})
        svg = ElementTree.parse(target.with_suffix(".svg"))
        svg_ids = {node.get("id") for node in svg.iter()}
        require(checked_artists and checked_artists <= svg_ids, f"Missing plotted elements in {stem}.svg")
        with Image.open(target.with_suffix(".png")) as png:
            require(png.format == "PNG" and png.size == tuple(round(size * 300) for size in fig.get_size_inches())
                    and all(abs(dpi - 300) < 0.02 for dpi in png.info.get("dpi", (0, 0))),
                    f"Invalid PNG size or DPI: {stem}")
            png.verify()
        plt.close(fig)
        files.extend((f"{stem}.png", f"{stem}.svg"))
        checked_artists.clear()

    def bars(ax, specs, xlabel):
        for i, (key, label, scale) in enumerate(specs):
            pos = [v + (i - (len(specs) - 1) / 2) * 0.31 for v in y]
            values = [r[key] / scale for r in rows]
            rectangles = ax.barh(pos, values, height=0.28 if len(specs) > 1 else 0.55, color=colors,
                                 alpha=1 if i == 0 else 0.58, edgecolor=colors, hatch="" if i == 0 else "///")
            for j, rect in enumerate(rectangles):
                check_artist(rect, (rect.get_width(),), (float(disk_metrics[j][key]) / scale,), f"{key}-{j}")
        if len(specs) > 1:
            ax.legend(handles=[Patch(facecolor="#4B6277", label=specs[0][1]),
                               Patch(facecolor="#B4C1CA", hatch="///", label=specs[1][1])],
                      frameon=False, loc="lower right")
        ax.set(xlabel=xlabel, xlim=(0, None))

    fig, axes = canvas("Parameter counts and checkpoint storage", 2)
    bars(axes[0], [("parameters", "Total", 1e6), ("trainable_parameters", "Trainable", 1e6)],
         "Parameter elements (millions)")
    bars(axes[1], [("checkpoint_mib", "File", 1)], "Serialized checkpoint file (MiB)")
    save(fig, "parameters_and_checkpoint_size")

    fig, axes = canvas("Per-frame latency", 2)
    for ax, (prefix, title) in zip(axes, (("model", "Model forward"), ("end_to_end", "End-to-end"))):
        for stat, marker, delta in zip(STATS, ("o", "s", "D"), (-0.19, 0, 0.19)):
            field = f"{prefix}_{stat}_ms"
            points = ax.scatter([r[field] for r in rows], [v + delta for v in y], marker=marker,
                                color=colors, s=33)
            check_artist(points, points.get_offsets()[:, 0].tolist(),
                         [float(r[field]) for r in disk_metrics], field)
        ax.legend(handles=[Line2D([], [], marker=marker, color="#405668", linestyle="none", label=label)
                           for marker, label in zip(("o", "s", "D"), ("Mean", "Median", "P95"))],
                  loc="lower right", frameon=False)
        scope = "Synchronized model forward" if prefix == "model" else "Decoded frame to postprocess output"
        ax.set(title=title, xlabel=f"Latency (ms/frame)\n{scope}", xlim=(0, 190))
    save(fig, "latency")

    fig, (ax,) = canvas("Sequential throughput · batch size 1")
    bars(ax, [("model_images_per_s", "Model forward", 1), ("end_to_end_images_per_s", "End-to-end", 1)],
         "Throughput (frames/s)")
    save(fig, "throughput")

    fig, (ax,) = canvas("Peak PyTorch GPU memory")
    bars(ax, [("peak_allocated_mib", "Allocated", 1), ("peak_reserved_mib", "Reserved", 1)], "Peak memory (MiB)")
    save(fig, "gpu_memory")

    fig, (ax,) = canvas("Components of mean end-to-end latency")
    left = [0.0] * len(rows)
    phases = (("pre_mean_ms", "Preprocessing", "#4C80A5"),
              ("model_mean_ms", "Model forward", "#304E68"),
              ("post_mean_ms", "Postprocessing", "#D79247"),
              ("residual_mean_ms", "Timer overhead", "#A65470"))
    for field, label, color in phases:
        if field == "residual_mean_ms" and all(r["residual_status"] == "roundoff" for r in breakdown):
            continue
        values = [max(0.0, r[field]) for r in breakdown]
        rectangles = ax.barh(y, values, left=left, color=color, height=0.56, label=label)
        for i, rect in enumerate(rectangles):
            # Rectangle widths can lose an ulp when Matplotlib subtracts the left coordinate.
            close(rect.get_width(), max(0.0, float(disk_breakdown[i][field])), f"plotted {field}")
            check_artist(rect, (rect.get_x(),), (left[i],), f"{field}-{i}")
        left = [a + b for a, b in zip(left, values)]
    for end, row in zip(left, disk_breakdown):
        close(end, float(row["end_to_end_mean_ms"]), "stacked E2E")
    ax.legend(loc="lower right", frameon=False)
    ax.set(xlabel="Mean stage time (ms/frame) · decoded frame to postprocess output", xlim=(0, None))
    save(fig, "latency_breakdown")

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6), sharey=True, layout="constrained")
    fig.suptitle("Object F1 and computational cost\n"
                 "IRDST-real Official Test · 8,130 frames per checkpoint · NVIDIA L4 · 3 px · Calibration FPPI cap 1.00",
                 fontsize=13, fontweight="bold")
    panels = (
        ("f1_vs_model_mean", "model_mean_ms", 1, "Mean model latency (ms/frame)\nSynchronized model forward", 200),
        ("f1_vs_end_to_end_mean", "end_to_end_mean_ms", 1,
         "Mean end-to-end latency (ms/frame)\nDecoded frame to postprocess output", 200),
        ("f1_vs_peak_allocated", "peak_allocated_mib", 1, "Peak allocated GPU memory (MiB)", 1200),
        ("f1_vs_parameters", "parameters", 1e6, "Parameter elements (millions)", 9),
    )
    offsets = [(5, -10), (6, 2), (6, -9), (5, 7), (7, 1), (7, -10), (7, 5), (7, 6)]
    disk_tradeoffs = read_csv(directory / "efficiency_tradeoffs.csv")
    for ax, (frontier, field, scale, xlabel, xmax) in zip(axes.flat, panels):
        front = {r["checkpoint"] for r in pareto if r["frontier"] == frontier and r["nondominated"]}
        disk_front = {r["checkpoint"] for r in disk_pareto
                      if r["frontier"] == frontier and r["nondominated"] == "True"}
        require(front == disk_front, f"Plot and Pareto CSV disagree: {frontier}")
        for i, row in enumerate(rows):
            key = row["checkpoint"]
            x, f1 = row[field] / scale, row["object_f1"]
            point = ax.scatter(x, f1, color=colors[i], s=35, zorder=3)
            expected = (float(disk_tradeoffs[i][field]) / scale, float(disk_tradeoffs[i]["object_f1"]))
            check_artist(point, point.get_offsets()[0], expected, f"{frontier}-point-{i}")
            if key in front:
                ring = ax.scatter(x, f1, facecolors="none", edgecolors="#182B39", s=112, zorder=3)
                check_artist(ring, ring.get_offsets()[0], expected, f"{frontier}-ring-{i}")
            ax.annotate(MODELS[key][1], (x, f1), xytext=offsets[i], textcoords="offset points", fontsize=8)
        ax.grid(linewidth=0.65)
        ax.set(xlabel=xlabel, xlim=(0, xmax), ylim=(0.885, 0.985))
    axes[0, 0].set_ylabel("Object F1")
    axes[1, 0].set_ylabel("Object F1")
    legend = [Line2D([], [], marker="o", linestyle="none", color=color, markersize=5,
                     label=f"{short}  {label}") for label, short, _, color in MODELS.values()]
    legend.append(Line2D([], [], marker="o", linestyle="none", color="#182B39", markerfacecolor="none",
                         label="Pareto-nondominated"))
    fig.legend(handles=legend, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    save(fig, "quality_efficiency_tradeoffs")

    fonts = {}
    for weight in ("normal", "bold"):
        font = Path(findfont(FontProperties(family="DejaVu Sans", weight=weight)))
        require(font.is_relative_to(Path(mpl.get_data_path())), "Expected a bundled Matplotlib font")
        fonts[font.name] = sha256(font)
    environment = {
        "python": platform.python_version(), "os": platform.system(), "os_release": platform.release(),
        "architecture": platform.machine(), "backend": mpl.get_backend(), "freetype": mpl.ft2font.__freetype_version__,
        "zlib_runtime": zlib.ZLIB_RUNTIME_VERSION, "fonts_sha256": fonts,
        "packages": {name: version(name) for name in ("matplotlib", "numpy", "Pillow", "contourpy",
                                                      "cycler", "fonttools", "kiwisolver", "packaging",
                                                      "pyparsing", "python-dateutil")},
    }
    return files, verified_points, environment


def verify_tables(directory, rows, breakdown, relative, pareto):
    metrics_json = read_json(directory / f"{METRICS}.json")
    require(metrics_json["schema"] == SCHEMA and metrics_json["checkpoints"] == rows,
            "JSON metrics changed during serialization")
    verify_csv(directory / f"{METRICS}.csv", metrics_json["checkpoints"])
    verify_csv(directory / "latency_breakdown.csv", breakdown)
    verify_csv(directory / "efficiency_tradeoffs.csv", relative)
    verify_csv(directory / "pareto_analysis.csv", pareto)
    for row in read_csv(directory / f"{METRICS}.csv"):
        for field in ("checkpoint", "peak_allocated", "peak_reserved"):
            require(float(row[f"{field}_mib"]) * 1048576 == int(row[f"{field}_bytes"]),
                    f"Unit conversion failed: {field}")
        for field in ("model", "end_to_end"):
            close(float(row[f"{field}_images_per_s"]) * float(row[f"{field}_mean_ms"]) / 1000, 1,
                  f"FPS round trip: {field}")
        require(row["flops"] == row["macs"] == "", "Unavailable complexity must be blank in CSV")
    for row in read_csv(directory / "latency_breakdown.csv"):
        total = float(row["end_to_end_mean_ms"])
        for phase in ("pre", "model", "post", "residual"):
            close(float(row[f"{phase}_pct_e2e"]) * total / 100, float(row[f"{phase}_mean_ms"]),
                  f"Latency share round trip: {phase}")
        close(sum(float(row[f"{p}_pct_e2e"]) for p in ("pre", "model", "post", "residual")), 100,
              "Unnormalized shares and residual")


PRIVATE_MARKERS = re.compile(
    r"(?i)(?:\b[a-z]:[\\/]|file://|(?:^|[\s\"'=])\\\\[^\s]+|/(?:Users|home|content|mnt|tmp|var)/"
    r"|\bMyDrive\b|\b[0-9a-f]{32}\b|\b(?:session_id|run_id|image_id|generation)\b)"
)


def verify_public_text(path):
    if path.suffix == ".png":
        from PIL import Image
        with Image.open(path) as png:
            content = "\n".join(str(value) for value in png.info.values() if isinstance(value, str))
    else:
        content = path.read_text(encoding="utf-8")
    require(not PRIVATE_MARKERS.search(content), f"Possible local path or private identifier in {path.name}")


def build(source, directory):
    rows, config, hashes, configuration = load_inputs(source)
    breakdown = latency_breakdown(rows)
    relative = tradeoffs(rows)
    pareto = pareto_analysis(rows)
    tables = {
        f"{METRICS}.csv": rows, "latency_breakdown.csv": breakdown,
        "efficiency_tradeoffs.csv": relative, "pareto_analysis.csv": pareto,
    }
    for name, table in tables.items():
        write_csv(directory / name, table)
    write_json(directory / f"{METRICS}.json", {"schema": SCHEMA, "checkpoints": rows})
    write_json(directory / "benchmark_protocol.json", benchmark_protocol(config, hashes, configuration))
    verify_tables(directory, rows, breakdown, relative, pareto)
    figures, plotted_values, environment = render_figures(directory, rows, breakdown, pareto)
    files = [*tables, f"{METRICS}.json", "benchmark_protocol.json", *figures]
    for name in files:
        verify_public_text(directory / name)
    summary = {
        "schema": SCHEMA, "status": "passed", "source_commit": SOURCE_COMMIT,
        "script_sha256": sha256(Path(__file__)), "table_and_figure_environment": environment,
        "counts": {"checkpoints": len(rows), "frames_per_checkpoint": FRAMES, "pareto_rows": len(pareto),
                   "verified_data_marks": plotted_values, "png_files": len(figures) // 2,
                   "svg_files": len(figures) // 2},
        "checks_passed": [
            "Public input file hashes and exact runtime/quality CSV–JSON agreement",
            "Unique eight-state roster, model/file identity and frozen test release/receipt chain",
            "Official Test runtime plus frozen 3 px/FPPI 1.00 point; 8,130 samples in each of four timers",
            "Separate 46-sample Train timing and 716-frame Calibration pass in historical stage export",
            "Object metric formulas, counts, fixed thresholds, sample sizes and device configuration",
            "Bytes/MiB round trips, FPS inversion, latency quantiles, raw E2E component residual and shares",
            "FLOPs/MACs null in JSON and blank in CSV",
            "Independent Pareto dominator sets and exact-tie/near-tie/incomparability fixture",
            "Serialized tables, figure artist coordinates against CSV, SVG element IDs and PNG DPI",
            "Allowlisted public schema fields and scan for private identifiers and local paths",
        ],
        "maximum_absolute_latency_residual_ms": max(abs(r["residual_mean_ms"]) for r in breakdown),
        "pareto_frontiers": {name: [r["checkpoint"] for r in pareto if r["frontier"] == name and r["nondominated"]]
                             for name in FRONTIERS},
        "files_sha256": {name: sha256(directory / name) for name in files},
    }
    write_json(directory / "verification.json", summary)
    verify_public_text(directory / "verification.json")
    return [*files, "verification.json"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT,
                        help="Public export root (has results/final_test, release and repro)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/computational_efficiency_analysis")
    parser.add_argument("--verify-only", action="store_true",
                        help="Build in scratch space and compare every generated file byte for byte with the export")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    try:
        if not args.verify_only:
            output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="irstd-efficiency-", dir=None if args.verify_only else output.parent) as scratch:
            stage = Path(scratch) / "export"
            stage.mkdir()
            os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "mpl")
            files = build(args.source_root.resolve(), stage)
            if args.verify_only:
                different = [name for name in files if not (output / name).is_file()
                             or (output / name).read_bytes() != (stage / name).read_bytes()]
                require(not different, "Byte verification differs: " + ", ".join(different))
            else:
                output.mkdir(exist_ok=True)
                collisions = [name for name in files if (output / name).exists() or (output / name).is_symlink()]
                require(not collisions or ((output / "benchmark_protocol.json").is_file()
                        and read_json(output / "benchmark_protocol.json").get("schema") == SCHEMA),
                        "Refusing to overwrite existing files outside a revision 5 export")
                for name in files:
                    os.replace(stage / name, output / name)
            if (output / "README.md").is_file():
                verify_public_text(output / "README.md")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Revision 5: {error}", file=sys.stderr)
        return 1
    action = "Byte-verified" if args.verify_only else "Generated and verified"
    print(f"{action} {len(files)} files for {len(MODELS)} Official Test checkpoints.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
