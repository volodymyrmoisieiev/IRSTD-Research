"""Replay the frozen IRSTD segmentation evaluator from archived FP32 test probabilities."""

import argparse
import ast
import hashlib
import inspect
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
import psutil

import extended_detection_analysis as phase1
from extended_detection_analysis import BUDGET, MODELS, SPLITS, YOLO, PRIMARY_TOLERANCE, require


SEGMENTATION = tuple(model for model in MODELS if model not in YOLO)
TEST_SPLITS = tuple(split for split in SPLITS if split != "holdout")
COHORT_SPLITS = {"test": TEST_SPLITS[:2], "external": TEST_SPLITS[2:]}
PHASE1 = Path("results/extended_detection_analysis")
PUBLIC = PHASE1 / "segmentation_pd_fppi"
PRIVATE = Path("outputs/segmentation_pd_fppi_analysis")
SHARD_SIZE = 128
DRIVE_FILES = "https://www.googleapis.com/drive/v3/files"
LOG = logging.getLogger("segmentation_pd_fppi")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def run_lock(path):
    # The OS releases the lock even after a forced stop. Leave the lock file in place.
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@dataclass(frozen=True)
class Shard:
    cohort: str
    model: str
    name: str
    drive_id: str
    size: int
    digest: str
    start: int
    end: int

    @property
    def key(self):
        return f"{self.cohort}_{self.model}_{self.name}"

    @property
    def group(self):
        return self.cohort, self.model


def frozen_components(source, external):
    notebooks = (source.project / "notebooks/27_All_Models_Final_Test_Colab.ipynb",
                 external.parent / "executed_release/37_Cross_Dataset_Evaluation_Colab.ipynb")
    definitions = []
    for notebook in notebooks:
        nodes = [node for cell in source.json(notebook)["cells"]
                 if cell["cell_type"] == "code" and "def components(" in "".join(cell["source"])
                 for node in ast.parse("".join(cell["source"])).body
                 if isinstance(node, ast.FunctionDef) and node.name == "components"]
        require(len(nodes) == 1, f"Expected a single frozen components function in {notebook.name}")
        definitions.append(nodes[0])
    require(ast.dump(definitions[0]) == ast.dump(definitions[1]), "Frozen component algorithms differ")
    scope = {"cv2": cv2, "np": np}
    exec(compile(ast.Module(body=definitions[:1], type_ignores=[]), "frozen_components", "exec"), scope)
    return scope["components"]


def manifest_frames(source, internal_config, external_config):
    root = source.project / "data/processed"
    internal = root / "irdst_real_splits.csv"
    external = root / "external_test_v1/manifest.csv"
    require(source.sha256(internal) == internal_config["dataset"]["parent_sha256"]
            and source.sha256(external) == external_config["data"]["files"]["manifest.csv"]["sha256"],
            "Cohort manifests differ from frozen releases")
    frames = {cohort: {} for cohort in COHORT_SPLITS}
    for row in source.csv(internal):
        if row["official_test"] == "True":
            key = row["original_split"] + "/" + row["image_id"]
            require(row["original_split"] == "test" and key not in frames["test"], "Invalid Official frame key")
            splits = COHORT_SPLITS["test"] if row["clean_test"] == "True" else ("official_test",)
            frames["test"][key] = row, splits
        else:
            require(row["clean_test"] != "True", "Clean frame outside Official")
    for row in source.csv(external):
        key = row["image_id"]
        require(key not in frames["external"] and row["dataset_source"] in COHORT_SPLITS["external"][1:],
                "Invalid external frame key or source")
        frames["external"][key] = row, ("external_test", row["dataset_source"])
    for cohort, rows in frames.items():
        for split in COHORT_SPLITS[cohort]:
            targets = [int(row["target_count"]) for row, splits in rows.values() if split in splits]
            require((len(targets), sum(targets)) == SPLITS[split][1:], f"Manifest denominator differs for {split}")
    return frames


def indexed_shards(source, internal, external, frames):
    shards = []
    for row in source.csv(internal / "RAW_PROBABILITY_SHARDS.csv"):
        file = Path(row["relative_path"])
        require(file.parent.parts == ("checkpoints", row["checkpoint"], "test"), "Invalid internal index path")
        shards.append(Shard("test", row["checkpoint"], file.name, row["drive_id"], int(row["bytes"]),
                            row["sha256"], int(row["first_official_frame_index_1based"]) - 1,
                            int(row["last_official_frame_index_1based"])))
    files = source.json(external.parent / "DRIVE_METADATA.json")["files"]
    for relative, (drive_id, size, digest) in files.items():
        parts = Path(relative).parts
        if parts[0] == "full" and relative.endswith(".npz"):
            require(len(parts) == 4 and parts[1] == "checkpoints", "Invalid external index path")
            end = int(Path(parts[-1]).stem.rsplit("_", 1)[-1])
            start = ((end - 1) // SHARD_SIZE) * SHARD_SIZE
            shards.append(Shard("external", parts[2], parts[-1], drive_id, size, digest, start, end))
    require(len(shards) == len({s.drive_id for s in shards}) == len({s.key for s in shards}) == 360
            and sum(s.size for s in shards) == 55_023_860_144, "Archive inventory differs from verified index")
    groups = defaultdict(list)
    for shard in sorted(shards, key=lambda s: (*s.group, s.start)):
        groups[shard.group].append(shard)
    require(set(groups) == {(cohort, model) for cohort in frames for model in SEGMENTATION},
            "Unexpected archive checkpoint or cohort")
    for (cohort, model), group in groups.items():
        directory = checkpoint_dir(internal, external, cohort, model)
        receipt = source.json(directory / "COMPLETE.json")["payload"]["files"]
        require({s.name for s in group} == {name for name in receipt if name.endswith(".npz")},
                f"Receipt and archive index differ for {cohort}/{model}")
        expect_start = 0
        for shard in group:
            require(shard.start == expect_start and shard.end == min(shard.start + SHARD_SIZE, len(frames[cohort]))
                    and shard.name == f"raw_probabilities_{shard.end:05d}.npz"
                    and (shard.size, shard.digest) == (receipt[shard.name]["bytes"], receipt[shard.name]["sha256"]),
                    f"Broken range or file identity for {shard.key}")
            expect_start = shard.end
        require(expect_start == len(frames[cohort]), f"Incomplete shard coverage for {cohort}/{model}")
    return groups


def checkpoint_dir(internal, external, cohort, model):
    if cohort == "external":
        return external / "checkpoints" / model
    return internal / "checkpoints" / model / "test"


def select_pilots(groups, frames):
    # Sample each of the eight checkpoint/cohort groups. External examples span all three datasets.
    preferred = ("NUDT-SIRST", "IRSTD-1k", "SIRST-V2", "NUDT-SIRST")
    pilots = []
    for index, model in enumerate(SEGMENTATION):
        internal = groups["test", model]
        pilots.append(internal[0] if index == 0 else internal[-1])
        external = groups["external", model]
        ordered = tuple(frames["external"].values())
        pure = [s for s in external if {splits[-1] for _, splits in ordered[s.start:s.end]} == {preferred[index]}]
        require(pure, f"No pilot shard for {preferred[index]}")
        pilots.append(pure[-1])
    return pilots


def load_prior(source, frozen, internal, external):
    directory = source.project / PHASE1
    prior = source.json(directory / "verification.json")
    require(prior["status"] == "passed", "Phase 1 verification did not pass")
    tables = []
    for name in ("pd_fppi_segmentation_test_points.csv", "pd_fppi_yolo_test.csv"):
        path = directory / name
        require(source.sha256(path) == prior["files_sha256"][name], f"Phase 1 digest differs for {name}")
        table = []
        for row in source.csv(path):
            metadata = {name: row[name] for name in ("checkpoint", "split", "frozen_budgets", "evidence")}
            numbers = phase1.object_metrics(phase1.row_counts(row))
            require(numbers["gt_objects"] == int(row["gt_objects"]), "Invalid Phase 1 GT denominator")
            phase1.check_reference(numbers, row, (name, row["checkpoint"], row["split"]))
            table.append(metadata | {"threshold": float(row["threshold"]),
                                     "tolerance_px": int(row["tolerance_px"]),
                                     "primary_operating_point": row["primary_operating_point"] == "true"} | numbers)
        tables.append(table)
    original, _ = phase1.load_references(source, internal, external, frozen)
    prior_seg, yolo = tables
    expected = {(model, split) for model in SEGMENTATION for split in TEST_SPLITS}
    require(len(prior_seg) == 24 and {(r["checkpoint"], r["split"]) for r in prior_seg} == expected,
            "Missing segmentation operating point in Phase 1")
    for row in prior_seg + yolo:
        model, split, threshold = (row[key] for key in ("checkpoint", "split", "threshold"))
        require((row["images"], row["gt_objects"]) == SPLITS[split][1:]
                and row["tolerance_px"] == PRIMARY_TOLERANCE
                and row["frozen_budgets"] == phase1.frozen_budgets(frozen, model, threshold),
                "Phase 1 row differs from frozen test policy")
        if row["primary_operating_point"]:
            ref = original[model, split, PRIMARY_TOLERANCE]
            require(threshold == float(ref["threshold"]), "Phase 1 threshold differs from original reference")
            phase1.check_reference(row, ref, (model, split))
    require(len(yolo) == len({(r["checkpoint"], r["split"], r["threshold"]) for r in yolo}) == 720
            and {r["checkpoint"] for r in yolo} == set(YOLO)
            and all(r["primary_operating_point"] and r["evidence"] == "frozen_point_only" for r in prior_seg)
            and all(r["evidence"] == "saved_yolo_candidates" for r in yolo), "Unexpected Phase 1 coverage")
    return prior_seg, yolo


def reference_frames(source, internal, external, frames, frozen):
    references = {}
    for cohort, rows in frames.items():
        for model in SEGMENTATION:
            threshold = frozen[model]["thresholds"][BUDGET]["threshold"]
            directory = checkpoint_dir(internal, external, cohort, model)
            source.receipt(directory, ("per_object.jsonl.gz", "per_image.jsonl.gz"))
            objects = phase1.load_objects(directory / "per_object.jsonl.gz", rows, threshold)
            counts = {}
            for row in phase1.json_lines(directory / "per_image.jsonl.gz"):
                if row["threshold"] == threshold and row["tolerance_px"] == PRIMARY_TOLERANCE:
                    key = row["image_key"]
                    require(key in rows and key not in counts and tuple(row["splits"]) == rows[key][1],
                            f"Invalid frozen frame counts for {cohort}/{model}")
                    counts[key] = tuple(row[name] for name in ("tp", "fp", "fn", "pixel_tp", "pixel_fp", "pixel_fn"))
            require(list(objects) == list(counts) == list(rows), f"Frozen frame order differs for {cohort}/{model}")
            references[cohort, model] = {key: (objects[key][0], counts[key]) for key in counts}
    return references


def check_operating_point(key, prediction, matches, binary, mask, expected, counts):
    for field, name in (("centers", "predicted_centers_xy"), ("boxes", "predicted_boxes_xyxy"),
                        ("scores", "predicted_scores")):
        require(prediction[field].tolist() == expected[name], f"Frozen {field} differ for {key}")
    saved_pairs = [(m["prediction_index"], m["target_index"], m["distance_px"]) for m in expected["matches"]]
    require(len(matches) == len(saved_pairs) and all(a[:2] == b[:2] and phase1.close(a[2], b[2])
                                                     for a, b in zip(matches, saved_pairs)),
            f"Frozen matching differs for {key}")
    tp = len(matches)
    pixel_tp = int(np.count_nonzero(binary & mask))
    observed = (tp, len(prediction["centers"]) - tp, len(expected["target_centers_xy"]) - tp,
                pixel_tp, int(binary.sum()) - pixel_tp, int(mask.sum()) - pixel_tp)
    require(observed == counts, f"Frozen object or pixel counts differ for {key}: {observed} vs {counts}")


def replay_frame(key, probabilities, row, expected, counts, grid, fixed, project, decode, components, matcher):
    shape = (int(row["image_height"]), int(row["image_width"]))
    require(probabilities.shape == shape and probabilities.dtype == np.float32,
            f"Unexpected FP32 map shape or dtype for {key}")
    p_min, p_max = float(probabilities.min()), float(probabilities.max())
    require(0 <= p_min <= p_max <= 1, f"Nonfinite or out-of-range probability map for {key}")
    mask_path = project / row["mask_path"]
    if "mask_sha256" in row:
        require(sha256(mask_path) == row["mask_sha256"], f"External mask checksum differs for {key}")
    mask = decode(mask_path, annotation=True) > 0
    require(mask.shape == shape and int(mask.sum()) == int(row["mask_foreground_pixels"]),
            f"Native mask geometry or foreground count differs for {key}")
    targets = components(mask)
    require((targets["areas"].tolist(), targets["centers"].tolist(), targets["boxes"].tolist())
            == phase1.ground_truth(expected) and len(targets["centers"]) == int(row["target_count"]),
            f"Canonical GT components differ for {key}")
    totals = []
    for threshold in grid:
        if np.float32(threshold) > p_max and threshold != fixed:
            totals.append((1, 0, 0, len(targets["centers"])))
            continue
        binary = probabilities >= threshold
        predictions = components(binary, probabilities if threshold == fixed else None)
        matches = matcher(predictions["centers"], targets["centers"], PRIMARY_TOLERANCE)
        if threshold == fixed:
            check_operating_point(key, predictions, matches, binary, mask, expected, counts)
        tp = len(matches)
        totals.append((1, tp, len(predictions["centers"]) - tp, len(targets["centers"]) - tp))
    return totals, p_min, p_max


class ArchiveIntegrityError(ValueError):
    pass


def verify_blob(shard, path):
    if path.stat().st_size != shard.size or sha256(path) != shard.digest:
        raise ArchiveIntegrityError(f"Size or SHA-256 differs for {shard.key}")


class Replay:
    def __init__(self, project, private, workers):
        self.project, self.private, self.workers = project, private, workers
        self.source = phase1.Sources(project)
        internal = project / "outputs/final_test" / phase1.INTERNAL_RUN
        external = project / "outputs/cross_dataset_evaluation" / phase1.EXTERNAL_RUN / "full"
        self.internal, self.external = internal, external
        config = self.source.json(internal / "frozen_configuration.json")
        other = self.source.json(external / "37_Cross_Dataset_Evaluation_Frozen.json")
        require(self.source.json(external / "ACCEPTED.json")["mode"] == "full" and other["save_predictions"] is True,
                "Expected the accepted External Full release with saved predictions")
        require(all(config["evaluation"][name] == other["evaluation"][name]
                    for name in ("matching", "mask_components", "primary_tolerance_px"))
                and config["evaluation"]["primary_tolerance_px"] == PRIMARY_TOLERANCE,
                "Unexpected frozen evaluation policy")
        self.frozen = self.source.json(internal / "frozen_operating_points.json")
        configured = config["evaluation"]["policy"]["thresholds"]
        require(len(configured) == len(set(configured)) == 25 and all(0 < value < 1 for value in configured),
                "Invalid frozen segmentation threshold grid")
        self.grids = {}
        for model in SEGMENTATION:
            thresholds = {v["threshold"] for v in self.frozen[model]["thresholds"].values() if v["threshold"] is not None}
            fixed = self.frozen[model]["thresholds"][BUDGET]["threshold"]
            require(thresholds == {fixed}, f"Unexpected additional frozen operating point for {model}")
            self.grids[model] = sorted(set(configured) | thresholds)
        self.frames = manifest_frames(self.source, config, other)
        self.grouped = indexed_shards(self.source, internal, external, self.frames)
        self.ordered = {cohort: tuple(frames) for cohort, frames in self.frames.items()}
        self.pilots = select_pilots(self.grouped, self.frames)
        self.shards = self.pilots + [s for group in self.grouped.values() for s in group if s not in self.pilots]
        self.matcher = phase1.frozen_matcher(self.source)
        self.components = frozen_components(self.source, external)
        self.prior, self.yolo = load_prior(self.source, self.frozen, internal, external)
        self.references = reference_frames(self.source, internal, external, self.frames, self.frozen)
        self.source.sha256(project / "notebooks/pilot_data.py")
        sys.path.insert(0, str(project / "notebooks"))
        from pilot_data import decode

        self.decode = decode
        self.identity = fingerprint({"sources": self.source.hashes, "thresholds": self.grids,
                                     "engine": inspect.getsource(replay_frame) + inspect.getsource(check_operating_point),
                                     "numpy": np.__version__, "opencv": cv2.__version__})
        self.downloads = private / "downloads"
        self.checkpoints = private / "checkpoints"
        for directory in (self.downloads, self.checkpoints):
            require(directory.resolve() == directory, "Managed staging and checkpoint directories must stay in outputs")
            directory.mkdir(exist_ok=True)

    def keys(self, shard):
        return self.ordered[shard.cohort][shard.start:shard.end]

    def support(self, shard):
        result = {split: [0, 0] for split in COHORT_SPLITS[shard.cohort]}
        for key in self.keys(shard):
            row, splits = self.frames[shard.cohort][key]
            for split in splits:
                result[split][0] += 1
                result[split][1] += int(row["target_count"])
        return result

    def read_checkpoint(self, shard):
        path = self.checkpoints / f"{shard.key}.json"
        if not path.exists():
            return None
        try:
            record = read_json(path)
            payload = record["payload"]
            require(record["sha256"] == fingerprint(payload), "Payload SHA-256 differs")
            self.validate_payload(shard, payload)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Invalid checkpoint {path.name}: {error}") from error
        return record

    def validate_payload(self, shard, payload):
        require((payload["analysis"], payload["archive_sha256"], payload["coverage_sha256"], payload["grid"])
                == (self.identity, shard.digest, fingerprint(self.keys(shard)), self.grids[shard.model])
                and payload["checked_frozen_frames"] == shard.end - shard.start,
                f"Checkpoint identity or frame coverage differs for {shard.key}")
        support = self.support(shard)
        require(payload["totals"].keys() == support.keys(), f"Checkpoint split coverage differs for {shard.key}")
        p_min, p_max = payload["probability_range"]
        require(0 <= p_min <= p_max <= 1, f"Checkpoint probability range differs for {shard.key}")
        for split, counts in payload["totals"].items():
            require(len(counts) == len(payload["grid"]), f"Checkpoint threshold coverage differs for {shard.key}")
            for point in counts:
                require(len(point) == 4 and all(type(value) is int and value >= 0 for value in point)
                        and [point[0], point[1] + point[3]] == support[split],
                        f"Invalid checkpoint counts for {shard.key}/{split}")
                require(point[0] > 0 or not any(point[1:]),
                        f"Nonzero counts for an empty shard split: {shard.key}/{split}")
        if shard.cohort == "test":
            official, clean = COHORT_SPLITS[shard.cohort]
            require(all(clean_value <= official_value
                        for clean_point, official_point in zip(payload["totals"][clean], payload["totals"][official])
                        for clean_value, official_value in zip(clean_point, official_point)),
                    f"Clean shard counts exceed Official counts for {shard.key}")
        else:
            pooled, *datasets = COHORT_SPLITS[shard.cohort]
            require(np.array_equal(np.array(payload["totals"][pooled]),
                                   sum(np.array(payload["totals"][dataset]) for dataset in datasets)),
                    f"External shard pool differs from its parts for {shard.key}")

    def process(self, shard, path, pool):
        begin = time.perf_counter()
        verify_blob(shard, path)
        verified = time.perf_counter()
        keys = self.keys(shard)
        frames = self.frames[shard.cohort]
        references = self.references[shard.group]
        grid = self.grids[shard.model]
        fixed = self.frozen[shard.model]["thresholds"][BUDGET]["threshold"]
        totals = {split: np.zeros((len(grid), 4), dtype=np.int64) for split in COHORT_SPLITS[shard.cohort]}
        p_min, p_max = 1.0, 0.0
        peak_rss = psutil.Process().memory_info().rss
        with np.load(path, allow_pickle=False) as archive:
            entries = archive.zip.infolist()
            require([entry.filename for entry in entries] == [key + ".npy" for key in keys],
                    f"NPZ frame order, coverage, or uniqueness differs for {shard.key}")
            for key, entry in zip(keys, entries):
                row = frames[key][0]
                pixels = int(row["image_height"]) * int(row["image_width"])
                require(pixels * 4 < entry.file_size <= pixels * 4 + 4096,
                        f"NPY entry size differs from expected FP32 dimensions for {shard.key}")

            def evaluate(key, probability):
                return replay_frame(key, probability, frames[key][0], *references[key], grid, fixed,
                                    self.project, self.decode, self.components, self.matcher)

            remaining = iter(keys)
            while batch := list(islice(remaining, self.workers)):
                # At most one decompressed probability map per worker is resident.
                jobs = [pool.submit(evaluate, key, archive[key]) for key in batch]
                for key, job in zip(batch, jobs):
                    counts, low, high = job.result()
                    p_min, p_max = min(p_min, low), max(p_max, high)
                    for split in frames[key][1]:
                        totals[split] += counts
                memory = psutil.Process().memory_info()
                peak_rss = max(peak_rss, getattr(memory, "peak_wset", memory.rss))
        payload = {"analysis": self.identity, "archive_sha256": shard.digest,
                   "coverage_sha256": fingerprint(keys), "grid": grid, "checked_frozen_frames": len(keys),
                   "probability_range": [p_min, p_max], "totals": {split: value.tolist() for split, value in totals.items()}}
        self.validate_payload(shard, payload)
        return {"payload": payload, "sha256": fingerprint(payload), "performance": {
            "verify_s": verified - begin, "replay_s": time.perf_counter() - verified, "peak_rss_bytes": peak_rss,
            "workers": self.workers}}

    def validate_inventory(self):
        path = self.private / "drive_inventory.json"
        try:
            inventory = read_json(path)
        except FileNotFoundError:
            raise ValueError(
                f"Missing private Drive inventory: {path}. Restore the accepted drive_inventory.json "
                "under outputs/segmentation_pd_fppi_analysis/ before local staging or --watch."
            ) from None
        observed = {}
        for group in inventory:
            for file in group["files"]:
                require(file["can_download"] is True and file["id"] not in observed,
                        "Duplicate or non-downloadable file in live Drive inventory")
                observed[file["id"]] = (group["group"], file["name"], file["size"])
        expected = {s.drive_id: ("/".join(s.group), s.name, s.size) for s in self.shards}
        require(observed == expected, "Live Drive inventory differs from frozen shard index")
        return len(observed)

    def plan(self):
        entries = []
        complete = self.load_all()
        for shard in self.shards:
            entries.append({"key": shard.key, "id": shard.drive_id, "bytes": shard.size, "sha256": shard.digest,
                            "pilot": shard in self.pilots, "complete": shard.key in complete})
        atomic_json(self.private / "plan.json", {"analysis": self.identity, "shards": entries})
        LOG.info("Inventory: %d shards, %d bytes, %d completed", len(entries), sum(s.size for s in self.shards), len(complete))

    def load_all(self):
        known = {f"{s.key}.json" for s in self.shards}
        require({p.name for p in self.checkpoints.glob("*.json")} <= known, "Unexpected checkpoint files")
        return {s.key: record for s in self.shards if (record := self.read_checkpoint(s)) is not None}


def free_space(path, size):
    require(shutil.disk_usage(path).free >= size + 1024**3, "Insufficient free disk space for the next shard")


def stage_response(shard, directory, request, attempts):
    import requests

    target = directory / shard.key
    pending = target.with_suffix(".part")
    transfer = target.with_suffix(".transfer.json")
    if target.exists():
        verify_blob(shard, target)
        return target
    downloaded = 0
    for attempt in range(1, attempts + 1):
        free_space(directory, shard.size)
        started = time.perf_counter()
        try:
            digest = hashlib.sha256()
            size = 0
            with request() as response, pending.open("wb") as handle:
                if response.status_code != 200:
                    raise requests.RequestException(f"HTTP {response.status_code}")
                for block in response.iter_content(2**20):
                    size += len(block)
                    downloaded += len(block)
                    if size > shard.size:
                        raise ArchiveIntegrityError("Received more bytes than the indexed shard size")
                    digest.update(block)
                    handle.write(block)
                handle.flush()
                os.fsync(handle.fileno())
            if size != shard.size or digest.hexdigest() != shard.digest:
                raise ArchiveIntegrityError("Downloaded shard size or SHA-256 differs")
            atomic_json(transfer, {"bytes": downloaded, "seconds": time.perf_counter() - started, "attempt": attempt})
            pending.replace(target)
            return target
        except (requests.RequestException, ArchiveIntegrityError) as error:
            # Requests exceptions can embed the authenticated URL. Record a type and HTTP status only.
            LOG.warning("Transfer %s: attempt %d/%d (%s)", shard.key, attempt, attempts, type(error).__name__)
            if attempt == attempts:
                raise ValueError(f"Transfer failed for {shard.key} after {attempts} attempts") from None
            time.sleep(min(15, 2**attempt))
        finally:
            pending.unlink(missing_ok=True)


def drive_session():
    try:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
    except ImportError:
        raise ValueError("--drive-adc requires google-auth and requests in this Python environment") from None
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.readonly"])
    return AuthorizedSession(credentials)


def inventory_from_adc(replay, session):
    groups = []
    for (cohort, model), group in replay.grouped.items():
        files = []
        for shard in group:
            response = session.get(f"{DRIVE_FILES}/{shard.drive_id}", timeout=30,
                                   params={"supportsAllDrives": "true",
                                           "fields": "id,name,size,sha256Checksum,capabilities(canDownload),trashed"})
            require(response.status_code == 200, f"Drive metadata HTTP {response.status_code} for {shard.key}")
            row = response.json()
            require(not row.get("trashed") and row.get("sha256Checksum", shard.digest) == shard.digest,
                    f"Remote file differs for {shard.key}")
            files.append({"id": row["id"], "name": row["name"], "size": int(row["size"]),
                          "can_download": row["capabilities"]["canDownload"]})
        groups.append({"group": f"{cohort}/{model}", "files": files})
    atomic_json(replay.private / "drive_inventory.json", groups)


def pilot_gate(replay, completed, *, create=True):
    if not all(shard.key in completed for shard in replay.pilots):
        return None
    path = replay.private / "pilot.json"
    digests = {s.key: completed[s.key]["sha256"] for s in replay.pilots}
    # Retain these two controls for verification without re-downloading the archive.
    controls = replay.pilots[:2]
    if path.exists():
        report = read_json(path)
        payload = report["payload"]
        require(fingerprint(payload) == report["sha256"] and payload["checkpoints"] == digests
                and payload["replayed_controls"] == [s.key for s in controls], "Invalid pilot verification receipt")
        return payload
    if not create:
        return None

    with ThreadPoolExecutor(max_workers=1) as pool:
        for shard in controls:
            blob = replay.downloads / shard.key
            require(blob.is_file(), f"Repeat check requires the retained pilot control {shard.key}")
            repeated = replay.process(shard, blob, pool)
            require(repeated["payload"] == completed[shard.key]["payload"], f"Repeat replay differs for {shard.key}")
    result = {"checkpoints": digests, "replayed_controls": [s.key for s in controls],
              "frames": sum(s.end - s.start for s in replay.pilots),
              "bytes": sum(s.size for s in replay.pilots)}
    atomic_json(path, {"payload": result, "sha256": fingerprint(result)})
    LOG.info("Pilot passed: %d shards, %d frames, %d repeated controls", len(digests), result["frames"], len(controls))
    return result


def update_status(replay, completed, pilot, status):
    performance = [record["performance"] for record in completed.values()]
    transfers = list(replay.private.rglob("*.transfer.json"))
    atomic_json(replay.private / "status.json", {
        "status": status, "available_shards": len(replay.shards), "complete_shards": len(completed),
        "pending_shards": len(replay.shards) - len(completed), "pilot_passed": pilot is not None,
        "verified_archive_bytes": sum(s.size for s in replay.shards if s.key in completed),
        "recorded_transfer_bytes": sum(read_json(path)["bytes"] for path in transfers),
        "last_recorded_failure_is_archive_integrity_error": (
            (replay.private / "last_failure.json").is_file()
            and read_json(replay.private / "last_failure.json")["type"] in {"ArchiveIntegrityError", "BadZipFile"}
        ),
        "processing_s": sum(p["verify_s"] + p["replay_s"] for p in performance),
        "peak_rss_bytes": max((p["peak_rss_bytes"] for p in performance), default=0),
        "workers": replay.workers,
    })


def process_ready(replay, args, session):
    completed = replay.load_all()
    pilot = pilot_gate(replay, completed)
    LOG.info("Resume: %d/%d validated checkpoints", len(completed), len(replay.shards))
    pending = [s for s in replay.shards if s.key not in completed]
    processed = 0
    waiting = False
    with ThreadPoolExecutor(max_workers=replay.workers) as pool:
        while pending and (args.max_shards is None or processed < args.max_shards):
            eligible = pending if pilot else [s for s in pending if s in replay.pilots]
            ready = next((s for s in eligible if (replay.downloads / s.key).is_file()), None)
            if ready is None:
                if session:
                    ready = eligible[0]
                    shard_url = f"{DRIVE_FILES}/{ready.drive_id}"
                    stage_response(ready, replay.downloads, lambda: session.get(
                        shard_url, params={"alt": "media", "supportsAllDrives": "true"},
                        stream=True, timeout=(15, 90)), args.retries)
                else:
                    if not waiting:
                        update_status(replay, completed, pilot, "waiting_for_staged_files")
                        waiting = True
                    if args.watch:
                        time.sleep(2)
                        continue
                    break
            waiting = False
            source = replay.downloads / ready.key
            LOG.info("Replaying %s (%d bytes)", ready.key, ready.size)
            try:
                record = replay.process(ready, source, pool)
            except (ArchiveIntegrityError, BadZipFile, ValueError) as error:
                atomic_json(replay.private / "last_failure.json", {"shard": ready.key, "reason": str(error),
                                                                   "type": type(error).__name__})
                update_status(replay, completed, pilot, "blocked")
                raise
            atomic_json(replay.checkpoints / f"{ready.key}.json", record)
            completed[ready.key] = replay.read_checkpoint(ready)
            pending.remove(ready)
            processed += 1
            if pilot is None:
                pilot = pilot_gate(replay, completed)
            if not args.keep_downloads and ready not in replay.pilots[:2]:
                source.unlink()
            update_status(replay, completed, pilot, "complete" if not pending else "processing")
            LOG.info("Completed %d/%d: %.2f s, %d frames", len(completed), len(replay.shards),
                     record["performance"]["replay_s"], record["payload"]["checked_frozen_frames"])
    update_status(replay, completed, pilot, "complete" if not pending else "incomplete")
    return completed, pilot


def make_tables(replay, completed):
    segment, verification = [], []
    prior = {(row["checkpoint"], row["split"]): row for row in replay.prior}
    for (cohort, model), expected in replay.grouped.items():
        support = {shard: replay.support(shard) for shard in expected}
        for split in COHORT_SPLITS[cohort]:
            # A shard with zero frames in this view cannot affect its denominator or curve.
            required = [shard for shard in expected if support[shard][split][0]]
            records = [completed[s.key]["payload"] for s in required if s.key in completed]
            baseline = prior[model, split]
            grid = replay.grids[model]
            progress = sum(r["totals"][split][0][0] for r in records)
            checked_gt = sum(r["totals"][split][0][1] + r["totals"][split][0][3] for r in records)
            status = "pending_full_coverage"
            replay_counts = {f"replayed_{name}": None for name in ("tp", "fp", "fn")}
            if len(records) == len(required):
                blocks = [r["totals"][split] for r in records]
                matrix = np.sum(blocks, axis=0, dtype=np.int64).tolist()
                independent = [list(map(sum, zip(*points))) for points in zip(*reversed(blocks))]
                require(matrix == independent, f"Aggregation differs under reversed shard order for {model}/{split}")
                for threshold, counts in zip(grid, matrix):
                    metrics = phase1.object_metrics(counts)
                    require((metrics["images"], metrics["gt_objects"]) == SPLITS[split][1:],
                            f"Final test denominators differ for {model}/{split}/{threshold}")
                    point = phase1.curve_point(model, split, threshold, replay.frozen, metrics, "replayed_fp32")
                    if point["primary_operating_point"]:
                        phase1.check_reference(point, baseline, (model, split, threshold))
                        status = "matched"
                        replay_counts = {f"replayed_{name}": point[name] for name in ("tp", "fp", "fn")}
                    segment.append(point)
                require(status == "matched", f"No frozen threshold on the replay grid for {model}/{split}")
            else:
                segment.append(baseline)
            verification.append({"checkpoint": model, "split": split, "threshold": baseline["threshold"],
                                 "tolerance_px": PRIMARY_TOLERANCE, "status": status, "images": baseline["images"],
                                 "gt_objects": baseline["gt_objects"], "frames_checked": progress,
                                 "gt_objects_checked": checked_gt,
                                 "shards_replayed": len(records), "shards_expected": len(required)}
                                | {f"reference_{name}": baseline[name] for name in ("tp", "fp", "fn")}
                                | replay_counts)

    def sort_key(row):
        return tuple(MODELS).index(row["checkpoint"]), TEST_SPLITS.index(row["split"]), row["threshold"]

    def add_precision(row):
        return row | {"object_precision": phase1.ratio(row["tp"], row["tp"] + row["fp"]) or 0.0}

    segment = sorted((add_precision(row) for row in segment), key=sort_key)
    combined = sorted(segment + [add_precision(row) for row in replay.yolo], key=sort_key)
    require(len(combined) == len({(r["checkpoint"], r["split"], r["threshold"]) for r in combined})
            and len(verification) == 24, "Duplicate curve row or missing operating-point verification")
    return {"pd_fppi_segmentation_test": segment, "pd_fppi_all_models_test": combined,
            "operating_points_verification": sorted(verification, key=sort_key)}


def plot_test(rows, models, title, note, directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.labelcolor": "#263340", "text.color": "#1B2733", "xtick.color": "#263340",
        "ytick.color": "#263340", "grid.color": "#DCE4EB", "grid.linewidth": 0.65,
        "svg.fonttype": "none", "svg.hashsalt": "segmentation_pd_fppi_analysis",
    })
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.4))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.11, top=0.87, hspace=0.59, wspace=0.24)
    fig.suptitle(title, x=0.09, y=0.98, ha="left", fontsize=16, fontweight="bold")
    handles = [Line2D([], [], color=MODELS[model][1], linestyle=MODELS[model][2], label=MODELS[model][0])
               for model in models]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, 0.944),
               frameon=False, ncols=4, borderaxespad=0, columnspacing=1.5)
    fig.supxlabel("False positives per image (symlog scale)", y=0.062, fontsize=10)
    fig.supylabel("Probability of detection (Pd)", x=0.021, fontsize=10)
    fig.text(0.09, 0.026, note, fontsize=8, color="#435567")
    for ax, split in zip(axes.flat, TEST_SPLITS):
        name, images, gt = SPLITS[split]
        panel = [row for row in rows if row["split"] == split]
        ax.set_title(f"{name}  |  {images:,} frames · {gt:,} GT", loc="left")
        ax.grid(axis="y")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set(xlim=(0, max(0.012, max(r["fppi"] for r in panel) * 1.18)), ylim=(0, 1.035))
        ax.axvline(0, color="#9BAAB8", linewidth=0.55)
        for model in models:
            _, color, style = MODELS[model]
            points = [r for r in panel if r["checkpoint"] == model]
            curve = [r for r in points if r["evidence"] != "frozen_point_only"]
            if curve:
                ax.plot([r["fppi"] for r in curve], [r["pd"] for r in curve], color=color, linestyle=style,
                        linewidth=1.2, marker=".", markersize=3.1, clip_on=False)
            frozen = next(r for r in points if r["primary_operating_point"])
            marker = "D" if frozen["evidence"] == "frozen_point_only" else "o"
            ax.scatter(frozen["fppi"], frozen["pd"], s=39, edgecolors=color, facecolors="white",
                       marker=marker, linewidths=1.15, zorder=5, clip_on=False)
    phase1.save_figure(fig, directory, plt)


def verify_exports(folder, tables):
    import csv
    from xml.etree import ElementTree

    from PIL import Image

    result = read_json(folder / "segmentation_pd_fppi_metrics.json")
    require(result["tables"] == tables, "Metrics JSON differs from computed tables")
    for name, rows in tables.items():
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames == list(rows[0]) and list(reader) == [
                {key: phase1.csv_value(value) for key, value in row.items()} for row in rows], f"CSV differs for {name}")
    plots = {}
    for name in ("pd_fppi_segmentation_test", "pd_fppi_all_models_test"):
        with Image.open(folder / f"{name}.png") as image:
            width, height = image.size
            require(image.format == "PNG" and width >= 2000 and height >= 1000
                    and all(abs(dpi - 300) < 0.1 for dpi in image.info["dpi"]), f"Invalid PNG format for {name}")
            low, high = image.convert("L").getextrema()
            require(high - low > 120, f"PNG lacks visible content for {name}")
        with Image.open(folder / f"{name}.png") as image:
            image.verify()
        svg = "{http://www.w3.org/2000/svg}"
        root = ElementTree.parse(folder / f"{name}.svg").getroot()
        labels = [item.text for item in root.iter(svg + "text") if item.text]
        require(root.tag == svg + "svg" and root.get("viewBox") and next(root.iter(svg + "path"), None) is not None
                and all(any(SPLITS[split][0] in label for label in labels) for split in TEST_SPLITS),
                f"Invalid SVG panels for {name}")
        plots[name] = {"png_pixels": [width, height], "dpi": 300, "svg_text_labels": len(labels)}
    return plots


def export_readme(metadata):
    shards = metadata["shards"]
    points = metadata["points"]
    complete = metadata["status"] == "passed"
    header = "Повний тестовий прогін" if complete else "Часткове покриття тестового прогону"
    omitted = shards["pending_above_connector_limit"]
    limit_note = ""
    if omitted:
        limit_note = (f"\nДля {omitted['shards']} очікуваних зовнішніх шардів ({omitted['bytes']:,} байтів) "
                      f"потрібен канал, який підтримує файли понад {omitted['limit_bytes'] // 1024**2} MiB.\n")
    return f"""# Правка №4 · Другий етап · Pd–FPPI

**{header}.** Перевірено {shards['processed']} з {shards['available']} шардів. Відтворено {points['replayed_fp32']}
точок із FP32-карт і звірено {points['frozen_matched']} з 24 зафіксованих робочих точок.
Для вибірок із неповним покриттям подано {points['phase1_segmentation_markers']} раніше виміряних точок
з ознакою `frozen_point_only`. У спільному порівнянні використано {points['phase1_yolo']} точок YOLO з першого етапу.
{limit_note}

Використано нативні FP32-імовірності після sigmoid, включний поріг `p >= t`, 8-зв’язні компоненти SAUF
і вихідне взаємно-однозначне центроїдне зіставлення при 3 px. Виконано вимірювання на зафіксованій сітці
від 0,05 до 0,999. Для YOLO збережено сітку першого етапу від 0,001 до 0,999. Показники одержано з сум
лічильників TP, FP і FN. За конвенцією оригінального оцінювача Precision дорівнює нулю, коли TP + FP = 0.
У знаменник FPPI входять усі кадри, включно з 510 негативними кадрами SIRST-V2.
Кільця позначають відтворені або перевірені робочі точки, ромби — збережені точки сегментації для вибірок
із неповним покриттям. Development Holdout і Full Calibration залишаються у матеріалах першого етапу.

| Матеріал | Файли |
| --- | --- |
| Тестова сегментація | [CSV](pd_fppi_segmentation_test.csv) · [PNG](pd_fppi_segmentation_test.png) · [SVG](pd_fppi_segmentation_test.svg) |
| Тестове порівняння всіх моделей | [CSV](pd_fppi_all_models_test.csv) · [PNG](pd_fppi_all_models_test.png) · [SVG](pd_fppi_all_models_test.svg) |
| Звірка робочих точок | [CSV](operating_points_verification.csv) |
| Агреговані дані та хеші | [JSON](segmentation_pd_fppi_metrics.json) · [Верифікація](verification.json) |

**Підпис для курсової.** Вісь FPPI має шкалу `symlog` із лінійною ділянкою 0–0,01 FPPI
та власний діапазон у кожній панелі. Кільця позначають заморожені основні точки. Для верстки використовуйте
SVG або PNG на ширину сторінки. Значення близьких маркерів наведено в CSV.

Середовище обох етапів, встановлення залежностей і [команди запуску](../REPRODUCIBILITY.md#запуск)
описано в [інструкції відтворення](../REPRODUCIBILITY.md). Звичайний локальний запуск і `--watch` потребують
прийнятого `outputs/segmentation_pd_fppi_analysis/drive_inventory.json`. NPZ розміщують у приватному
`downloads/` за полем `key` із `plan.json`. Для `--drive-adc` потрібні додаткові залежності та ADC на читання.
Режими `--report-available` і `--verify-only` працюють зі збереженими checkpoint-записами.

```powershell
.\\.venv\\Scripts\\python.exe -X utf8 -B .\\scripts/analysis/segmentation_pd_fppi_analysis.py --plan
.\\.venv\\Scripts\\python.exe -X utf8 -B .\\scripts/analysis/segmentation_pd_fppi_analysis.py --workers 2 --max-shards 8 --keep-downloads
.\\.venv\\Scripts\\python.exe -X utf8 -B .\\scripts/analysis/segmentation_pd_fppi_analysis.py --report-available
.\\.venv\\Scripts\\python.exe -X utf8 -B .\\scripts/analysis/segmentation_pd_fppi_analysis.py --verify-only
```

Журнал і часові мітки узгоджуються з повторним використанням 348 checkpoint-файлів без перезапису.
Повного набору їхніх файлових SHA-256 до історичного Resume серед доступних матеріалів не знайдено.
Фінальний snapshot фіксує digest `payload` усіх 360 записів. Незалежного криптографічного порівняння
всіх 348 файлів до й після історичного Resume немає.

Висновки стосуються зафіксованих чекпойнтів. Clean є підмножиною Official, а pooled External включає
три представлені зовнішні набори. Пороги між архітектурами мають різний зміст. Лінії з’єднують лише
виміряні точки в порядку порогів. Приватні NPZ, ID файлів Drive, журнал, план і checkpoint-файли
зберігаються в `outputs/segmentation_pd_fppi_analysis/`.
"""


def export(replay, completed, pilot, output, verify_only):
    tables = make_tables(replay, completed)
    segment = tables["pd_fppi_segmentation_test"]
    verification = tables["operating_points_verification"]
    complete = len(completed) == len(replay.shards)
    require(not complete or (pilot and all(r["status"] == "matched" for r in verification)),
            "Full test export requires the passed pilot and all frozen-point checks")
    limit_file = replay.private / "connector_limit.json"
    omitted = None
    if limit_file.is_file():
        limit = int(read_json(limit_file)["limit_bytes"])
        affected = [s for s in replay.shards if s.key not in completed and s.size > limit]
        if affected:
            omitted = {"shards": len(affected), "bytes": sum(s.size for s in affected), "limit_bytes": limit}
    metadata = {"status": "passed" if complete else "partial_coverage",
                "analysis_sha256": replay.identity, "tolerance_px": PRIMARY_TOLERANCE,
                "threshold_grids": replay.grids, "phase1_yolo_threshold_range": [0.001, 0.999],
                "shards": {"available": len(replay.shards), "processed": len(completed),
                           "pending": len(replay.shards) - len(completed),
                           "pending_above_connector_limit": omitted,
                           "processed_archive_bytes": sum(s.size for s in replay.shards if s.key in completed)},
                "points": {"replayed_fp32": sum(r["evidence"] == "replayed_fp32" for r in segment),
                           "phase1_segmentation_markers": sum(r["evidence"] == "frozen_point_only" for r in segment),
                           "phase1_yolo": len(replay.yolo),
                           "frozen_matched": sum(r["status"] == "matched" for r in verification)},
                "pilot": {"verified": pilot is not None, "shards": len(pilot["checkpoints"]) if pilot else 0,
                          "frames": pilot["frames"] if pilot else 0,
                          "identical_repeat_controls": len(pilot["replayed_controls"]) if pilot else 0},
                "validated_frame_checkpoint_pairs": sum(s.end - s.start for s in replay.shards if s.key in completed),
                "source_index_digests": {Path(name).name: digest for name, digest in replay.source.hashes.items()
                                         if Path(name).name in {"RAW_PROBABILITY_SHARDS.csv", "DRIVE_METADATA.json",
                                                               "pd_fppi_yolo_test.csv", "pd_fppi_segmentation_test_points.csv"}}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".segmentation-", dir=output.parent) as temp:
        folder = Path(temp)
        for name, rows in tables.items():
            phase1.write_csv(folder / f"{name}.csv", rows)
        phase1.write_json(folder / "segmentation_pd_fppi_metrics.json", {"metadata": metadata, "tables": tables})
        (folder / "README.md").write_text(export_readme(metadata), encoding="utf-8")
        line_note = "Measured threshold sequences at 3 px. Rings show the frozen primary operating points."
        if metadata["points"]["phase1_segmentation_markers"]:
            line_note += " Diamonds show archived operating points where a full curve is pending."
        plot_test(segment, SEGMENTATION, "Segmentation Pd–FPPI on test sets", line_note,
                  folder / "pd_fppi_segmentation_test")
        plot_test(tables["pd_fppi_all_models_test"], MODELS, "Pd–FPPI on test sets by model", line_note,
                  folder / "pd_fppi_all_models_test")
        plots = verify_exports(folder, tables)
        hashes = {path.name: sha256(path) for path in sorted(folder.iterdir())}
        report = metadata | {"files_sha256": hashes, "plots": plots,
                             "table_rows": {name: len(rows) for name, rows in tables.items()},
                             "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                                          "opencv": cv2.__version__, "matplotlib": phase1.matplotlib.__version__,
                                          "pillow": phase1.PIL.__version__}}
        phase1.write_json(folder / "verification.json", report)
        if verify_only:
            require(read_json(output / "verification.json") == report
                    and all(sha256(output / name) == digest for name, digest in hashes.items()),
                    "Current replay outputs differ from the previous verified exports")
            LOG.info("Verified byte-identical exports: %d files", len(hashes))
        else:
            output.mkdir(exist_ok=True)
            for name in (*hashes, "verification.json"):
                (folder / name).replace(output / name)
            atomic_json(replay.private / "export_snapshot.json", {
                "analysis": replay.identity,
                "checkpoints": {key: record["sha256"] for key, record in completed.items()},
                "verification_sha256": sha256(output / "verification.json"),
            })
    LOG.info("Export status %s: %d reconstructed FP32 points, %d/24 reproduced operating points",
             metadata["status"], metadata["points"]["replayed_fp32"], metadata["points"]["frozen_matched"])


def command_line():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--workers", type=int, default=2, help="CPU workers, with OpenCV fixed to one thread per call.")
    parser.add_argument("--retries", type=int, default=3, help="Download attempts per file with --drive-adc.")
    parser.add_argument("--max-shards", type=int, help="Maximum number of new shards in this invocation.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Write and validate the private shard plan.")
    mode.add_argument("--watch", action="store_true", help="Wait for externally staged shards.")
    mode.add_argument("--drive-adc", action="store_true", help="Use existing read-only Google ADC for catalog and media.")
    mode.add_argument("--report-available", action="store_true", help="Export completed curves and archived markers.")
    mode.add_argument("--verify-only", action="store_true", help="Regenerate and compare aggregate export hashes.")
    parser.add_argument("--repeat-controls", action="store_true", help="Recheck the retained pilot control NPZ files.")
    parser.add_argument("--keep-downloads", action="store_true", help="Retain all staged NPZ files after processing.")
    args = parser.parse_args()
    if min(args.workers, args.retries, args.max_shards if args.max_shards is not None else 1) < 1:
        parser.error("--workers, --retries and --max-shards must be positive")
    return args


def configure_log(private):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(private / "processing.log", encoding="utf-8")])


def main():
    args = command_line()
    project = args.project.resolve()
    private, public = project / PRIVATE, project / PUBLIC
    require(private.resolve() == private and public.resolve() == public,
            "Analysis output directories must stay in the configured project")
    private.mkdir(parents=True, exist_ok=True)
    configure_log(private)
    cv2.setNumThreads(1)
    reporting = args.report_available or args.verify_only
    with run_lock(private / ("export.lock" if reporting else "run.lock")):
        LOG.info("CPU workers=%d, logical CPUs=%d, available RAM=%d bytes, free disk=%d bytes",
                 args.workers, psutil.cpu_count(), psutil.virtual_memory().available, shutil.disk_usage(private).free)
        replay = Replay(project, private, args.workers)
        if not reporting:
            replay.plan()
        if args.plan:
            if (private / "drive_inventory.json").is_file():
                LOG.info("Remote download capability verified for %d shards", replay.validate_inventory())
            return
        if reporting:
            completed = replay.load_all()
            if args.verify_only:
                snapshot = read_json(private / "export_snapshot.json")
                required = snapshot["checkpoints"]
                require(snapshot["analysis"] == replay.identity and required.keys() <= completed.keys()
                        and snapshot["verification_sha256"] == sha256(public / "verification.json"),
                        "The last published export and its private checkpoint snapshot differ")
                completed = {key: completed[key] for key in required}
                require(all(row["sha256"] == required[key] for key, row in completed.items()),
                        "A checkpoint used for the last export has changed")
            pilot = pilot_gate(replay, completed, create=False)
            if args.repeat_controls:
                require(pilot is not None, "No passed pilot to replay")
                with ThreadPoolExecutor(max_workers=1) as pool:
                    for shard in replay.pilots[:2]:
                        repeated = replay.process(shard, replay.downloads / shard.key, pool)
                        require(repeated["payload"] == completed[shard.key]["payload"],
                                f"Repeated control differs for {shard.key}")
                LOG.info("Both retained control shards reproduced byte-identical checkpoint payloads")
            export(replay, completed, pilot, public, args.verify_only)
            return
        session = drive_session() if args.drive_adc else None
        try:
            if session:
                inventory_from_adc(replay, session)
            replay.validate_inventory()
            completed, pilot = process_ready(replay, args, session)
        finally:
            if session:
                session.close()
        if len(completed) == len(replay.shards):
            with run_lock(private / "export.lock"):
                export(replay, completed, pilot, public, verify_only=False)


if __name__ == "__main__":
    main()
