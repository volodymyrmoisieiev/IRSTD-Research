"""Recompute phase totals and projected budgets from public tables, offline."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2] / "results"
DATA = ROOT / "training_efficiency_analysis"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected, label):
    if not isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-10):
        raise ValueError(f"{label}: {actual} differs from {expected}")


def main():
    summary = json.loads((DATA / "training_resource_summary.json").read_bytes())
    lines = (ROOT / "training/epochs.md").read_text(encoding="utf-8").splitlines()
    epochs = read("epoch_duration_metrics.csv")
    models = read("training_times.csv")
    auxiliary = read("auxiliary_runs.csv")
    check(len(epochs), 60, "epoch count")
    check(len(models), 5, "model count")
    check(len({row["model"] for row in models}), 5, "unique models")
    hours = {}
    for model, record in zip(models, summary["models"], strict=True):
        name = model["model"]
        if name != record["model"]:
            raise ValueError(name)
        rows = [row for row in epochs if row["model"] == name]
        train, validation, totals = [], [], []
        for i, row in zip(range(1, 13), rows, strict=True):
            fields = lines[int(row["epochs_md_line"]) - 1].strip("|").split("|")
            check(row["epoch"], i, name)
            if fields[0].strip() != f"E{i}":
                raise ValueError(f"Epoch reference for {name}")
            t, v = float(row["train_s"]), float(row["validation_s"])
            check(t, fields[4], name)
            check(v, fields[5], name)
            check(t + v, row["phase_sum_s"], name)
            train.append(t)
            validation.append(v)
            totals.append(t + v)
        hours[name] = (sum(train) + sum(validation)) / 3600
        values = dict(train_s=sum(train), validation_s=sum(validation),
                      train_gpu_h=sum(train) / 3600, phase_gpu_h=hours[name])
        for label, series in [("train", train), ("validation", validation), ("epoch_phase", totals)]:
            values[label + "_mean_s"] = mean(series)
            values[label + "_median_s"] = median(series)
        for key, value in values.items():
            check(value, model[key], key)
            check(value, record[key], key)
        print(f"{name}: {hours[name]:.3f} GPU-h")

    total = summary["original_E1_validation"]["val_time_s"] / 3600
    for category in ("main", "pilot", "diagnostic"):
        rows = models if category == "main" else [r for r in auxiliary if r["category"] == category]
        t = sum(float(r["train_s"]) for r in rows)
        v = sum(float(r["validation_s" if category == "main" else "eval_s"]) for r in rows)
        phase = (t + v) / 3600
        for key, value in dict(histories=len(rows), epochs=sum(int(r["epochs"]) for r in rows),
                               train_s=t, evaluation_s=v, phase_gpu_h=phase).items():
            check(value, summary["groups"][category][key], category + " " + key)
        total += phase
        print(f"{category}: {phase:.3f} GPU-h")
    check(total, summary["confirmed_phase_gpu_h"], "documented phases")
    check(total + sum(summary["failed_worker_lower_s"]) / 3600,
          summary["covered_hours_including_separate_failed_workers"], "broader coverage")
    print(f"Documented phases: {total:.3f} GPU-h")

    pair = hours["U-Net Scratch"] + hours["SegFormer-B0 ImageNet"]
    scratch = [(float(r["train_s"]) * 27038 / 512 + float(r["eval_s"]) * 3020 / 128)
               * 12 / int(r["epochs"]) / 3600 for r in auxiliary if r["run"].startswith("pilot-segformer-")]
    for estimate, saved in zip(scratch, summary["scratch_projection_h"], strict=True):
        check(estimate, saved, "pilot extrapolation")
    scenarios = read("additional_training_scenarios.csv")
    check(len(scenarios), 6, "scenario count")
    for row in scenarios:
        n = int(row["seeds"])
        base, extra = {"U-Net + SegFormer ImageNet": (pair, False),
                       "SegFormer Scratch": (0, True), "all three": (pair, True)}[row["scenario"]]
        for bound, cost in [("low", min(scratch)), ("high", max(scratch))]:
            full = n * (base + (cost if extra else 0))
            check(full, row["full_gpu_h_" + bound], "full budget")
            check(full - base, row["additional_gpu_h_" + bound], "additional budget")
        print(f"Projected, {n} seeds, {row['scenario']}: {row['additional_gpu_h_low']} to "
              f"{row['additional_gpu_h_high']} additional GPU-h")


if __name__ == "__main__":
    main()
