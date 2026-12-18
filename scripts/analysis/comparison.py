"""Render the publication comparison from the frozen test exports."""
import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rows(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def comparison(roster):
    splits = ("official_test", "clean_test", "external_test")
    scores = {}
    for row in rows("final_test/full_test_metrics.csv") + rows("cross_dataset/cross_dataset_metrics.csv"):
        if row["split"] not in splits or row["fppi_cap"] != "1.0" or row["tolerance_px"] != "3":
            continue
        key = row["checkpoint"], row["split"]
        tp, fp, fn = (int(row[k]) for k in ("tp", "fp", "fn"))
        if key in scores or row["status"] != "measured" or not isclose(
                float(row["object_f1"]), 2 * tp / (2 * tp + fp + fn), rel_tol=1e-12):
            raise ValueError(key)
        scores[key] = row
    timings = [r for r in rows("final_test/runtime_metrics.csv") if r["stage"] == "test"]
    if (len(timings) != len(roster) or {r["checkpoint"] for r in timings} != set(roster)
            or set(scores) != {(c, s) for c in roster for s in splits}):
        raise ValueError("Unexpected comparison coverage")
    table = ["| Checkpoint | Threshold | Official Test F1 | Clean Test F1 | External F1 | Model FPS | End-to-end FPS |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 410" font-family="sans-serif" font-size="15" fill="#183449">',
           '<title>Object F1 from zero to one on each split</title>',
           '<rect width="900" height="410" fill="#f6f9fb"/>']
    for x, label in zip((18, 240, 460, 680), ("Checkpoint", "Official Test", "Clean Test", "External pooled")):
        svg.append(f'<text x="{x}" y="32" font-weight="bold">{label}</text>')
    for i, t in enumerate(timings):
        name = t["checkpoint"]
        data = [scores[name, s] for s in splits]
        threshold = data[0]["threshold"]
        if any(r["threshold"] != threshold for r in data):
            raise ValueError(name)
        f1 = [float(r["object_f1"]) for r in data]
        speeds = []
        for prefix in ("model_s", "end_to_end_s"):
            fps = float(t[prefix + "_images_per_s"])
            if (t[prefix + "_samples"] != data[0]["images"] or
                    not isclose(fps, 1000 / float(t[prefix + "_mean_ms"]), rel_tol=1e-12)):
                raise ValueError(name)
            speeds.append(f"{fps:.2f}")
        table.append("| " + " | ".join([name, threshold, *(f"{v:.4f}" for v in f1), *speeds]) + " |")
        y = 72 + 45 * i
        svg.append(f'<text x="18" y="{y}">{name}</text>')
        for x, v, color in zip((240, 460, 680), f1, ("#205583", "#407ca3", "#007970")):
            svg.append(f'<rect x="{x}" y="{y-12}" width="138" height="13" fill="#dce6ed"/>')
            svg.append(f'<rect x="{x}" y="{y-12}" width="{138*v:.3f}" height="13" fill="{color}"/>')
            svg.append(f'<text x="{x+145}" y="{y}">{v:.4f}</text>')
    return "\n".join(table), "\n".join(svg + ["</svg>", ""])
