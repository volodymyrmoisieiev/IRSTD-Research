"""Recompute external object metrics from frozen counts. No model dependencies."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

DATA = ["IRSTD-1k", "SIRST-V2", "NUDT-SIRST"]
MODELS = dict(zip(
    "unet-e12 dnanet-e10 dnanet-e12 segformer_imagenet-e12 yolo_scratch-e11 yolo_scratch-e12 yolo_coco-e08 yolo_coco-e12".split(),
    ["U-Net E12", "DNANet E10", "DNANet E12", "SegFormer E12",
     "YOLO Scratch E11", "YOLO Scratch E12", "YOLO COCO E8", "YOLO COCO E12"]
))
CAP, PX = 1.0, 3
PACKAGE = "frame_counts.json.gz"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def collect(args, thresholds, hashes):
    # One row per frame: target count followed by (TP, FP) for each model.
    manifest = read_csv(args.manifest)
    frames = {}
    for row in manifest:
        key, dataset = row["image_id"], row["dataset_source"]
        n = int(row["target_count"])
        check(key and key not in frames and dataset in DATA and n >= 0, key)
        check((n == 0) == (int(row["mask_foreground_pixels"]) == 0), key)
        frames[key] = (dataset, [n])
    for model, threshold in thresholds.items():
        path = args.checkpoints / model / "per_image.jsonl.gz"
        hashes[f"{model}/per_image.jsonl.gz"] = digest(path)
        seen = set()
        with gzip.open(path, "rt", encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                if r["threshold"] != threshold or r["tolerance_px"] != PX:
                    continue
                key = r["image_key"]
                dataset, counts = frames[key]
                check(key not in seen and dataset in r["splits"], (model, key))
                seen.add(key)
                check(r["tp"] + r["fn"] == counts[0], (model, key, "GT"))
                counts.extend([r["tp"], r["fp"]])
        check(seen == frames.keys(), f"Incomplete coverage: {model}")
    return {d: sorted(row for dataset, row in frames.values() if dataset == d) for d in DATA}


def summarize(frames, thresholds, reference):
    stats, metrics, empty = [], [], []
    check(set(frames) == set(DATA), "Dataset mismatch")
    for d in DATA:
        rows = frames[d]
        n = len(rows)
        check(n and all(len(r) == 17 and all(type(x) is int and x >= 0 for x in r)
                        for r in rows), d)
        negatives = sum(r[0] == 0 for r in rows)
        targets = sum(r[0] for r in rows)
        stats.append(dict(dataset=d, frames=n, empty_frames=negatives,
                          positive_frames=n-negatives, targets=targets, empty_fraction=negatives/n))
        for j, model in enumerate(MODELS):
            col = 1 + 2*j
            check(all(r[col] <= r[0] for r in rows), model)
            tp = sum(r[col] for r in rows)
            fp = sum(r[col+1] for r in rows)
            fn = targets - tp
            fe = sum(r[col+1] for r in rows if r[0] == 0)
            identity = dict(dataset=d, checkpoint=model, model=MODELS[model],
                            threshold=thresholds[model], tolerance_px=PX, fppi_cap=CAP)
            values = dict(images=n, tp=tp, fp=fp, fn=fn, object_f1=2*tp/(2*tp+fp+fn),
                          pd=tp/targets, fppi=fp/n)
            ref, = [r for r in reference if r["checkpoint"] == model and r["split"] == d
                    and r["status"] == "measured" and float(r["fppi_cap"]) == CAP
                    and float(r["tolerance_px"]) == PX]
            for k, v in dict(values, threshold=thresholds[model]).items():
                check(math.isclose(float(ref[k]), v, rel_tol=0, abs_tol=1e-12), (d, model, k))
            metrics.append(dict(identity, **values))
            empty.append(dict(identity, empty_frames=negatives, fp_empty=fe, fp_positive=fp-fe,
                              fppi_empty=fe/negatives if negatives else None,
                              fp_empty_fraction=fe/fp if fp else None))
    return dict(dataset_statistics=stats, per_dataset_metrics=metrics, empty_frame_metrics=empty)


def plots(out, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.hashsalt": "external", "figure.facecolor": "white"})
    metrics = result["per_dataset_metrics"]
    sirst = [r for r in metrics if r["dataset"] == DATA[1]]
    series = {d: [r["object_f1"] for r in metrics if r["dataset"] == d] for d in DATA}
    comparison = {"Усі кадри (1024)": [r["fppi"] for r in sirst],
                  "Порожні кадри (510)": [r["fppi_empty"] for r in result["empty_frame_metrics"]
                                          if r["dataset"] == DATA[1]]}
    for name, title, label, groups, limit in [
        ("object_f1", "Об’єктна F1 на зовнішніх наборах даних", "Об’єктна F1", series, 1),
        ("sirst_v2_fppi", "Хибні детекції на SIRST-V2", "Хибні детекції на кадр (FPPI)", comparison, 2.5)
    ]:
        fig, ax = plt.subplots(figsize=(10, 6.8))
        fig.subplots_adjust(left=.235, right=.965, top=.855, bottom=.115)
        fig.suptitle(title, fontsize=15, y=.985)
        h = .78/len(groups)
        for j, (legend, values) in enumerate(groups.items()):
            y = [i + (j-(len(groups)-1)/2)*h for i in range(8)]
            ax.barh(y, values, h*.92, label=legend, color=["#245884", "#bf5b21", "#248674"][j])
        ax.set_yticks(range(8), list(MODELS.values()))
        ax.set_ylim(7.5, -.5)
        ax.set_xlim(0, limit)
        ax.set_xlabel(label)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=len(groups))
        for ext in ("png", "svg"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, metadata={"Date": None} if ext=="svg" else {})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "points", "metrics", "out", "manifest", "checkpoints", "package"):
        parser.add_argument("--"+flag, type=Path, required=flag in ("config","points","metrics","out"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not ((args.package and not (args.manifest or args.checkpoints)) or
            (not args.package and args.manifest and args.checkpoints)):
        parser.error("Use --package OR both --manifest and --checkpoints")
    hashes = {p.name: digest(p) for p in (args.config, args.points, args.metrics)}
    config, points = [json.loads(p.read_text("utf-8-sig")) for p in (args.config, args.points)]
    protocol = config["evaluation"]
    check(protocol["primary_tolerance_px"] == PX and protocol["primary_fppi_cap"] == CAP, "Protocol")
    thresholds = {}
    for model in MODELS:
        point = points[model]["thresholds"]["1.00"]
        t = point["threshold"]
        check(t == config["operating_thresholds"][model]["1.00"] and
              point["calibration_point"]["tolerance_px"] == PX, model)
        thresholds[model] = t
    header = dict(schema=1, checkpoints=list(MODELS), thresholds=thresholds, tolerance_px=PX,
                  fppi_cap=CAP, config_sha256=digest(args.config))
    if args.package:
        hashes[args.package.name] = digest(args.package)
        with gzip.open(args.package, "rt", encoding="utf8") as f:
            packet = json.load(f)
        frames = packet.pop("frames")
        check(packet == header, "Package configuration mismatch")
    else:
        hashes[args.manifest.name] = digest(args.manifest)
        check(digest(args.manifest) == config["data"]["files"]["manifest.csv"]["sha256"], "Manifest")
        frames = collect(args, thresholds, hashes)
    result = summarize(frames, thresholds, read_csv(args.metrics))
    out = args.out
    check(not out.exists() or not any(out.iterdir()), "Use a new or empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    if not args.package:
        compressed = gzip.compress(json.dumps(dict(header, frames=frames), separators=(",",":")).encode(), mtime=0)
        (out / PACKAGE).write_bytes(compressed)
    verification = dict(status="passed", protocol=header, input_sha256=hashes,
                        origin=protocol["threshold_origin"], manifest_ids_checked=not bool(args.package),
                        rows_per_checkpoint=sum(map(len, frames.values())),
                        matched_reference_rows=len(result["per_dataset_metrics"]),
                        checked_fields="images threshold tp fp fn object_f1 pd fppi".split(),
                        absolute_tolerance=1e-12, coverage=result["dataset_statistics"],
                        package_sha256=digest(args.package or out / PACKAGE))
    for name, rows in result.items():
        with (out / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: "N/A" if v is None else v for k,v in row.items()} for row in rows)
    for name, obj in [("extended_metrics", result), ("verification", verification)]:
        (out / (name+".json")).write_text(dump(obj), encoding="utf8")
    if not args.no_plots:
        plots(out, result)
    print("Verified", verification["matched_reference_rows"], "rows in", out)


if __name__ == "__main__":
    main()
