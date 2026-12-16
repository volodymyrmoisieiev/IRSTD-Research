"""Freeze and verify the development-only E01 Pilot dataset."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image


MANIFEST = Path("data/processed/irdst_pilot_s2026.csv")
DATASET = PurePosixPath("data/raw/IRDST/IRDST_real")
SOURCE_SHA256 = "39dcc1921e73db383876a579cafbda2656350f01a00a39229a4d29a403bcdcbc"
PILOT_SHA256 = "4284967422958a7ca77629a14b47da0b093eec042563f18ee901ae26978d62c9"
SPLIT_SIZES = {"train": 512, "validation": 128}
PARENT_SIZES = {"train": 27038, "validation": 4772}
PROBE_IDS = ("00018170", "00003003")
FIELDS = ("pilot_role", "image_id", "original_split", "development_split", "image_path", "mask_path",
          "image_width", "image_height", "target_count", "mask_foreground_pixels", "pixel_sha256",
          "mask_sha256", "target_areas_px")


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pixel_digest(pixels):
    result = hashlib.sha256(json.dumps([pixels.dtype.str, pixels.shape]).encode("ascii") + b"\0")
    result.update(np.ascontiguousarray(pixels).data)
    return result.hexdigest()


def asset(dataset, row, key):
    kind = {"image_path": "images", "mask_path": "masks"}[key]
    relative = PurePosixPath(kind, "train", f"{row['image_id']}.png")
    if (not row["image_id"].isascii() or len(row["image_id"]) != 8 or not row["image_id"].isdigit()
            or PurePosixPath(row[key]) != DATASET / relative):
        raise ValueError(f"Unexpected Pilot {key} for {row['image_id']}.")
    return Path(dataset).joinpath(*relative.parts)


def decode(path, *, annotation=False):
    with Image.open(path) as image:
        pixels = np.asarray(image)
    eligible = (np.uint8, np.bool_) if annotation else (np.uint8,)
    if pixels.ndim != 2 or pixels.dtype not in eligible:
        raise ValueError(f"Expected single-channel uint8: {path}.")
    return pixels


def mask_areas(mask):
    foreground = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    y, x = np.nonzero(foreground)
    if not len(y):
        return []
    foreground = foreground[y.min():y.max() + 1, x.min():x.max() + 1]
    _, labels = cv2.connectedComponents(foreground, connectivity=8)
    return sorted(np.bincount(labels.ravel())[1:].tolist())


def verify_frame(dataset, row, *, frozen):
    image = decode(asset(dataset, row, "image_path"))
    mask_path = asset(dataset, row, "mask_path")
    mask = decode(mask_path, annotation=True)
    shape = (int(row["image_height"]), int(row["image_width"]))
    areas = mask_areas(mask)
    if (image.shape != shape or mask.shape != shape or pixel_digest(image) != row["pixel_sha256"]
            or len(areas) != int(row["target_count"]) or sum(areas) != int(row["mask_foreground_pixels"])):
        raise ValueError(f"Pilot image or mask differs from development record {row['image_id']}.")
    values = {"mask_sha256": digest(mask_path), "target_areas_px": ";".join(map(str, areas))}
    if frozen and any(row[key] != value for key, value in values.items()):
        raise ValueError(f"Frozen Pilot mask differs for {row['image_id']}.")
    return values


def load_manifest(path):
    if digest(path) != PILOT_SHA256:
        raise ValueError(f"Frozen Pilot manifest SHA-256 mismatch: {path}.")
    with Path(path).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    counts = Counter(row["pilot_role"] for row in rows)
    if (counts != {**SPLIT_SIZES, "probe": len(PROBE_IDS)}
            or len({row["image_id"] for row in rows}) != len(rows)
            or len({row["pixel_sha256"] for row in rows}) != len(rows)
            or {row["image_id"] for row in rows if row["pilot_role"] == "probe"} != set(PROBE_IDS)):
        raise ValueError("Pilot split counts, IDs, exact pixels or probes differ from the frozen plan.")
    for row in rows:
        split = "validation" if row["pilot_role"] == "validation" else "train"
        if row["original_split"] != "train" or row["development_split"] != split:
            raise ValueError("Pilot data must come from the original Train partition.")
    return rows


def verify_assets(manifest, dataset):
    from time import perf_counter

    started = perf_counter()
    rows = load_manifest(manifest)
    for row in rows:
        verify_frame(dataset, row, frozen=True)
    return {"manifest_sha256": PILOT_SHA256, "train": SPLIT_SIZES["train"],
            "validation": SPLIT_SIZES["validation"], "probes": len(PROBE_IDS),
            "decoded_images_and_masks": len(rows), "seconds": round(perf_counter() - started, 2)}


def resolution(row):
    return int(row["image_width"]), int(row["image_height"])


def stratified_positions(rows, count, seed):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(resolution(row), []).append(index)
    quotas = {shape: divmod(count * len(indices), len(rows)) for shape, indices in groups.items()}
    shortfall = count - sum(floor for floor, _ in quotas.values())
    extra = sorted(groups, key=lambda shape: (-quotas[shape][1], shape))[:shortfall]
    rng = np.random.default_rng(seed)
    selected = []
    for shape in sorted(groups):
        selected.extend(rng.choice(groups[shape], quotas[shape][0] + (shape in extra), replace=False))
    return sorted(map(int, selected))


def distribution(rows, areas):
    return {
        "images": len(rows), "targets": len(areas),
        "width_x_height": dict(sorted(Counter(f"{w}x{h}" for w, h in map(resolution, rows)).items())),
        "targets_per_image": dict(sorted(Counter(row["target_count"] for row in rows).items())),
        "target_area_px": dict(zip(("1-4", "5-8", "9-16", "17+"),
                                   (int(n) for n in np.histogram(areas, [1, 5, 9, 17, np.inf])[0]))),
        "area_median": float(np.median(areas)),
    }


def prepare(source, dataset):
    if digest(source) != SOURCE_SHA256:
        raise ValueError("The frozen parent split manifest differs.")
    parents = {key: [] for key in SPLIT_SIZES}
    with Path(source).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["development_split"] not in parents:
                continue
            if (row["original_split"] != "train" or row["official_test"] != "False"
                    or row["clean_test"] != "False" or row["exclusion_reason"]
                    or row["segmentation_eligible"] != "True" or row["dataset_source"] != "IRDST-real"
                    or row["segmentation_annotation_source"] != "binary_mask_gt_zero"):
                raise ValueError(f"Ineligible development row {row['image_id']}.")
            parents[row["development_split"]].append(row)
    parent_rows = parents["train"] + parents["validation"]
    if ({key: len(rows) for key, rows in parents.items()} != PARENT_SIZES
            or len({row["image_id"] for row in parent_rows}) != len(parent_rows)
            or len({row["pixel_sha256"] for row in parent_rows}) != len(parent_rows)
            or any(len(row["pixel_sha256"]) != 64 for row in parent_rows)):
        raise ValueError("Parent development split integrity check failed.")
    manifest_rows = []
    summary = {"parent_manifest_sha256": SOURCE_SHA256, "seeds": {"train": 2026, "validation": 2027}}
    for split, rows in parents.items():
        seed = summary["seeds"][split]
        positions = stratified_positions(rows, SPLIT_SIZES[split], seed)
        if positions != stratified_positions(rows, SPLIT_SIZES[split], seed):
            raise ValueError("Pilot selection was not reproducible.")
        parent_areas = []
        for row in rows:
            expected = int(row["mask_foreground_pixels"])
            if row["target_count"] == "1":
                parent_areas.append(expected)
                continue
            areas = mask_areas(decode(asset(dataset, row, "mask_path"), annotation=True))
            if len(areas) != int(row["target_count"]) or sum(areas) != expected:
                raise ValueError(f"Parent mask components differ for {row['image_id']}.")
            parent_areas.extend(areas)
        selected = [rows[index] for index in positions]
        selected_areas = []
        for row in selected:
            values = verify_frame(dataset, row, frozen=False)
            manifest_rows.append({**row, **values, "pilot_role": split})
            selected_areas.extend(map(int, values["target_areas_px"].split(";")))
        summary[split] = {"parent": distribution(rows, parent_areas),
                          "pilot": distribution(selected, selected_areas)}
    for image_id in PROBE_IDS:
        row = next(row for row in parents["train"] if row["image_id"] == image_id)
        manifest_rows.append({**row, **verify_frame(dataset, row, frozen=False), "pilot_role": "probe"})
    return manifest_rows, summary


def write_bundle(project, destination):
    project, destination = Path(project), Path(destination)
    manifest = project / MANIFEST
    dataset = project / DATASET
    rows = load_manifest(manifest)
    verify_assets(manifest, dataset)
    sources = ("02_Preprocessing.ipynb", "05_UNet.ipynb", "06_DNANet.ipynb", "07_SegFormer.ipynb",
               "09_Run_Experiments.ipynb", "training_state.py", "model_reporting.py", "run_experiments.py",
               "pilot_data.py")
    with ZipFile(destination, "x", compression=ZIP_STORED) as archive:
        for relative in ("EXPERIMENT_PROTOCOL.md", MANIFEST, *(f"notebooks/{name}" for name in sources)):
            archive.write(project / relative, str(relative).replace("\\", "/"))
        for row in rows:
            for key in ("image_path", "mask_path"):
                archive.write(asset(dataset, row, key), row[key])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    action.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    if args.bundle:
        write_bundle(project, args.bundle)
    elif args.verify:
        print(json.dumps(verify_assets(project / MANIFEST, project / DATASET), indent=2))
    else:
        rows, summary = prepare(project / "data/processed/irdst_real_splits.csv", project / DATASET)
        contents = io.StringIO(newline="")
        writer = csv.DictWriter(contents, FIELDS, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        selection = hashlib.sha256(contents.getvalue().encode("utf-8")).hexdigest()
        if selection != PILOT_SHA256 or digest(project / MANIFEST) != selection:
            raise ValueError("The regenerated Pilot differs from the frozen manifest.")
        print(json.dumps({**summary, "pilot_manifest_sha256": selection}, indent=2))
