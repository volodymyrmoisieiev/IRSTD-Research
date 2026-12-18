"""Check published tables and plots without private inputs or model execution."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cross_dataset_extended_analysis as external
import extended_detection_analysis as detection
import segmentation_pd_fppi_analysis as segmentation
import test_sensitivity_analysis as sensitivity

RESULTS = Path(__file__).resolve().parents[2] / "results"


def check_panel():
    with (RESULTS / "final_test/runtime_metrics.csv").open(encoding="utf-8-sig") as stream:
        source = {r["checkpoint"]: r for r in csv.DictReader(stream) if r["stage"] == "calibration"}
    with (RESULTS / "computational_efficiency_analysis/full_train_46_timing.csv").open(
            encoding="utf-8-sig") as stream:
        panel = list(csv.DictReader(stream))
    if len(panel) != 8 or len(source) != 8 or {r["checkpoint"] for r in panel} != set(source):
        raise ValueError("Full Train panel coverage")
    for row in panel:
        original = source[row["checkpoint"]]
        expected = dict(dataset_role="full_train", evaluation_stage="calibration")
        expected.update({k: v for k, v in original.items() if k in {
            "checkpoint", "warmup_per_original_shape", "batch_size", "precision",
            "file_io_included", "measurement_scope", "peak_allocated_bytes", "peak_reserved_bytes"
        } or k.startswith(("pre_s_", "model_s_", "post_s_", "end_to_end_s_"))})
        if row != expected or any(row[p + "_s_samples"] != "46" for p in ("pre", "model", "post", "end_to_end")):
            raise ValueError(row["checkpoint"])
    print("Full Train panel matches all eight calibration benchmark records.")


def main():
    check_panel()
    for folder, stem, module in [
        ("final_test/sensitivity_analysis", "sensitivity_metrics", sensitivity),
        ("cross_dataset/extended_analysis", "extended_metrics", external),
        ("extended_detection_analysis", "extended_detection_metrics", detection),
        ("extended_detection_analysis/segmentation_pd_fppi", "segmentation_pd_fppi_metrics", segmentation),
    ]:
        path = RESULTS / folder
        data = json.loads((path / (stem + ".json")).read_bytes())
        tables = data.get("tables", data)
        if module in (detection, segmentation):
            module.verify_exports(path, tables)
        else:
            for name, rows in tables.items():
                with (path / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                    empty = "N/A" if module is external else ""
                    expected = [{k: empty if v is None else str(v) for k, v in r.items()} for r in rows]
                    if list(csv.DictReader(stream)) != expected:
                        raise ValueError(name)
            with TemporaryDirectory() as tmp:
                detection.matplotlib.rcdefaults()
                module.plots(Path(tmp), tables)
                for plot in [*path.glob("*.png"), *path.glob("*.svg")]:
                    if plot.read_bytes() != (Path(tmp) / plot.name).read_bytes():
                        raise ValueError(f"Plot differs: {plot.name}")
        print(folder, sum(map(len, tables.values())), "rows verified")


if __name__ == "__main__":
    main()
