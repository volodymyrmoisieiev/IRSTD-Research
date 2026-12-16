"""Frozen E01 Full Training policy, role resolution, and epoch decisions."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path, PurePosixPath

import training_state as training


POLICY_PATH = Path(__file__).with_name("e01_full_policy.json")
POLICY = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
SELECTION = POLICY["selection"]
STOPPING = POLICY["stopping"]
DATASET_PREFIX = PurePosixPath("data/raw/IRDST/IRDST_real")
TRAIN_ROLES = {"full_train", "full_epoch_selection"}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def authorize(settings):
    """Validate explicit Full authorization before any dataset or model setup."""
    run_id = settings["run_id"]
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        raise ValueError("A Full run ID must be a path-safe identifier.")
    execution = settings.get("full_execution")
    if (settings.get("authorize_training") is not True or settings.get("full_authorization") != run_id
            or not isinstance(execution, dict) or execution.get("run_id") != run_id
            or not isinstance(execution.get("approval"), str) or not execution["approval"].strip()):
        raise PermissionError("Full Training requires a run-bound full_execution approval.")
    stage = execution.get("mode")
    initial = execution.get("initial_epochs")
    if type(initial) is not int or initial not in POLICY["initial_review_epochs"]:
        raise PermissionError("Authorize an initial review after exactly 1, 2, or 3 completed epochs.")
    if stage not in ("initial", "continue") or settings["resume"] != (
        "new" if stage == "initial" else "required"
    ):
        raise PermissionError("Use initial/new for scratch or continue/required for recovery.")
    if stage == "initial" and any(execution.get(key) for key in ("initial_reviewed", "no_feasible_reviewed")):
        raise PermissionError("Initial authorization cannot preapprove a later review.")
    for key in ("benchmark_review", "precision_review"):
        if not isinstance(execution.get(key), str) or not execution[key].strip():
            raise PermissionError(f"Record the approved {key} for this run before Full Training.")
    if stage == "continue" and any(
        not isinstance(execution.get(key), list) or len(execution[key]) > 1
        or any(type(epoch) is not int or epoch != expected for epoch in execution[key])
        for key, expected in (("initial_reviewed", initial), ("no_feasible_reviewed", STOPPING["no_feasible_review_epoch"]))
    ):
        raise PermissionError("Declare the exact reviewed epoch in each approval list (or use an empty list).")
    if type(execution.get("finalize_only", False)) is not bool or (execution.get("finalize_only") and stage != "continue"):
        raise PermissionError("Finalization alone requires continue/required authorization.")
    budget = execution.get("pause_after_epoch")
    if budget is not None and (type(budget) is not int or not 1 <= budget <= STOPPING["maximum_epochs"]):
        raise ValueError("An execution cap must be a positive epoch within the scientific limit.")
    return execution


def effective_config(settings, model_slug):
    execution = authorize(settings)
    model = POLICY["models"].get(model_slug)
    if (model is None or settings["experiment"] != POLICY["experiment"] or type(settings["seed"]) is not int
            or settings["seed"] != POLICY["seed"]
            or settings.get("preprocessing") != "IR" or settings.get("optimizer_update_limit") is not None
            or settings.get("pos_weight", POLICY["loss"]["pos_weight"]) != POLICY["loss"]["pos_weight"]):
        raise ValueError("Use a frozen E01 segmentation scratch configuration.")
    batch, accumulation = settings["physical_batch_size"], settings["accumulation_steps"]
    if (type(batch) is not int or type(accumulation) is not int or (batch, accumulation) not in ((1, 4), (2, 2), (4, 1))):
        raise ValueError("The approved effective Train batch size is 4.")
    batch_approval = execution.get("batch_approval")
    if batch != 1 and (not isinstance(batch_approval, str) or not batch_approval.strip()):
        raise PermissionError("A non-baseline physical batch needs recorded scientific approval.")
    defaults = POLICY["baseline"]
    maximum = settings.get("max_epochs")
    maximum = STOPPING["maximum_epochs"] if maximum is None else maximum
    if type(maximum) is not int or not STOPPING["minimum_epochs"] <= maximum <= STOPPING["maximum_epochs"]:
        raise ValueError("Freeze a scientific epoch budget in [12, 50]. Use pause_after_epoch for execution caps.")
    # Validation batching and FP16/FP32 forward behavior are frozen separately from Train batching.
    val_batch = execution.get("validation_batch_size", defaults["validation_batch_size"])
    workers = execution.get("workers", 0)
    pin_memory = execution.get("pin_memory", True)
    val_amp = execution.get("validation_amp", True)
    if (type(val_batch) is not int or val_batch < 1 or type(workers) is not int or workers < 0
            or type(pin_memory) is not bool or type(val_amp) is not bool):
        raise ValueError("Invalid frozen Full DataLoader or validation settings.")
    return {
        "run_id": settings["run_id"], "experiment": POLICY["experiment"], "stage": "Full",
        "model": model_slug, "model_variant": model["variant"], "seed": POLICY["seed"],
        "initialization": POLICY["initialization"], "learning_rate": model["learning_rate"],
        "weight_decay": POLICY["optimizer"]["weight_decay"], "optimizer": POLICY["optimizer"],
        "loss": POLICY["loss"], "pos_weight": POLICY["loss"]["pos_weight"],
        "scheduler": POLICY["scheduler"], "preprocessing": POLICY["preprocessing"],
        "selection": SELECTION, "stopping": STOPPING, "evaluation_split": "full_epoch_selection",
        "max_epochs": maximum, "initial_epochs": execution["initial_epochs"],
        "physical_batch_size": batch, "accumulation_steps": accumulation, "effective_batch_size": 4,
        "workers": workers, "pin_memory": pin_memory, "validation_batch_size": val_batch,
        "amp": True, "amp_initial_scale": defaults["amp_initial_scale"], "validation_amp": val_amp,
        "benchmark_review": execution["benchmark_review"], "precision_review": execution["precision_review"],
        "batch_approval": batch_approval,
    }


def read_roles(parent, overlay):
    """Read and verify frozen metadata. Return only allowlisted image records."""
    checksums = {"parent_sha256": training.manifest_digest(parent),
                 "overlay_sha256": training.manifest_digest(overlay)}
    if checksums != POLICY["manifest"]:
        raise ValueError("E01 Full parent manifest or role overlay checksum differs.")
    with Path(parent).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with Path(overlay).open(encoding="utf-8", newline="") as file:
        overlays = list(csv.DictReader(file))
    joined = {row["image_id"]: row for row in overlays}
    validation = [row for row in rows if row["development_split"] == "validation"]
    if len(joined) != len(overlays) or len(validation) != len(joined) or {
        row["image_id"] for row in validation
    } != set(joined):
        raise ValueError("The overlay must account for every parent Validation row exactly once.")
    roles = {role: [] for role in TRAIN_ROLES}
    counts = Counter()
    development_hashes, test_hashes, keys = set(), set(), set()
    for row in rows:
        key = (row["original_split"], row["image_id"])
        if key in keys:
            raise ValueError(f"Duplicate manifest identity: {key}")
        keys.add(key)
        digest = row["pixel_sha256"]
        if row["official_test"] == "True":
            counts["official_test"] += 1
            test_hashes.add(digest)
        if row["clean_test"] == "True":
            if row["official_test"] != "True":
                raise ValueError("Clean Test must be a subset of Official Test.")
            counts["clean_test"] += 1
        development = row["development_split"]
        if development not in ("train", "validation"):
            continue
        if (key[0] != "train" or not digest or digest in development_hashes
                or row["exclusion_reason"] or row["segmentation_eligible"] != "True"
                or row["dataset_source"] != "IRDST-real"
                or row["segmentation_annotation_source"] != "binary_mask_gt_zero"):
            raise ValueError(f"Invalid frozen development record: {key}")
        development_hashes.add(digest)
        if development == "validation" and joined[key[1]]["pixel_sha256"] != digest:
            raise ValueError(f"Overlay image hash differs for {key}")
        role = "full_train" if development == "train" else joined[key[1]]["full_role"]
        counts[role] += 1
        if role in TRAIN_ROLES:
            roles[role].append(row)
    if dict(counts) != POLICY["role_sizes"] or development_hashes & test_hashes:
        raise ValueError("Frozen role counts or exact-image boundaries differ.")
    return roles, {**checksums, "ordered_roles_sha256": fingerprint({
        role: [tuple(row[k] for k in ("original_split", "image_id", "pixel_sha256")) for row in records]
        for role, records in roles.items()
    })}


def authorized_records(roles, role):
    if role not in TRAIN_ROLES:
        raise PermissionError(f"Full Training may not access the {role} role.")
    return roles[role]


def cache_path(cache, row, field):
    kind = {"image_path": "images", "mask_path": "masks"}[field]
    image_id = row["image_id"]
    expected = PurePosixPath(kind, "train", f"{image_id}.png")
    if (row["original_split"] != "train" or not re.fullmatch(r"[0-9]{8}", image_id)
            or PurePosixPath(row[field]) != DATASET_PREFIX / expected):
        raise ValueError(f"Inconsistent {field} for allowed ID {image_id}.")
    path = cache.joinpath(*expected.parts)
    if path.resolve() != path:
        raise PermissionError(f"Unexpected resolved cache path for {image_id}.")
    return path


def verify_cache(cache, roles):
    """Check membership using names only, before admitting any image or mask access."""
    cache = Path(cache).resolve(strict=True)
    expected = {cache_path(cache, row, field)
                for role in TRAIN_ROLES for row in authorized_records(roles, role)
                for field in ("image_path", "mask_path")}
    actual = set()
    for folder in cache.iterdir():
        if (folder.name not in {"images", "masks"} or folder.is_symlink() or not folder.is_dir()):
            raise PermissionError(f"Unexpected cache entry: {folder.name}")
        for split in folder.iterdir():
            if split.name != "train" or split.is_symlink() or not split.is_dir():
                raise PermissionError(f"Unexpected cache split: {folder.name}/{split.name}")
            for path in split.iterdir():
                if path not in expected or path.is_symlink() or not path.is_file():
                    raise PermissionError(f"Unapproved cache asset: {path.relative_to(cache)}")
                actual.add(path)
    if actual != expected:
        raise FileNotFoundError(f"Full cache is missing {len(expected - actual)} allowlisted paths.")
    return cache


def score(point):
    return Fraction(2 * point["tp"], 2 * point["tp"] + point["fp"] + point["fn"])


def rank(point):
    return (score(point), -Fraction(point["fp"], point["images"]),
            -Fraction(str(point["threshold"])), -point.get("epoch", 0))


def summarize_sweep(metrics, results):
    if tuple(metrics.thresholds) != tuple(SELECTION["thresholds"]) or metrics.images < 1:
        raise ValueError("Full Epoch Selection requires a complete 25-threshold sweep.")
    tolerance = SELECTION["primary_tolerance_px"]
    points = [
        {"threshold": threshold, "images": metrics.images, **result["pixel"], "pixel_f1": result["pixel"]["dice"],
         **result["object"][tolerance],
         **{key: int(metrics.objects[threshold][tolerance][key]) for key in ("tp", "fp", "fn")}}
        for threshold, result in results.items()
    ]
    budgets = {}
    for cap in SELECTION["fppi_caps"]:
        within = [point for point in points if Fraction(point["fp"], point["images"]) <= Fraction(str(cap))]
        eligible = [point for point in within if point["tp"] > 0]
        point = max(eligible, key=rank, default=None)
        reason = None if point else ("no_true_positive_at_budget" if within else "all_points_over_budget")
        budgets[f"{cap:.2f}"] = {"point": point, "reason": reason}
    fixed = next(point for point in points if point["threshold"] == SELECTION["fixed_threshold"])
    sensitivity = []
    selected = {entry["point"]["threshold"] for entry in budgets.values() if entry["point"]}
    for threshold in sorted(selected | {fixed["threshold"]}):
        for tol in SELECTION["diagnostic_tolerances_px"]:
            sensitivity.append({"threshold": threshold, "tolerance_px": tol, **results[threshold]["object"][tol],
                                **{key: int(metrics.objects[threshold][tol][key]) for key in ("tp", "fp", "fn")}})
    return {"points": points, "operating_points": budgets, "fixed": fixed, "sensitivity": sensitivity}


def initial_progress():
    return {"first_feasible_epoch": None, "best_f1": None, "without_improvement": 0,
            "best_point": None, "early_stopped": False}


def observe_epoch(progress, scheduler, epoch, point):
    """Mutate each control once for a valid epoch, with exact F1-only improvement."""
    current = score(point) if point else None
    previous = Fraction(*progress["best_f1"]) if progress["best_f1"] else None
    strict = current is not None and (previous is None or current > previous)
    if current is not None or previous is not None:
        observed = float(current) if current is not None else 0.0
        if strict and observed == scheduler.best:
            # Two distinct rationals can round to the same double.
            scheduler.best = math.nextafter(observed, -math.inf)
        scheduler.step(observed)
        if strict:
            if previous is None:
                progress["first_feasible_epoch"] = epoch
            progress.update(best_f1=[current.numerator, current.denominator], without_improvement=0)
        else:
            progress["without_improvement"] += 1
    candidate = {**point, "epoch": epoch} if point else None
    best = progress["best_point"]
    improved = candidate is not None and (best is None or rank(candidate) > rank(best))
    if improved:
        progress["best_point"] = candidate
    progress["early_stopped"] = (epoch >= STOPPING["minimum_epochs"]
                                 and progress["without_improvement"] >= STOPPING["patience"])
    return improved


def boundary_status(config, execution, epoch, progress):
    if epoch >= config["initial_epochs"] and config["initial_epochs"] not in execution.get("initial_reviewed", []):
        return "Paused", "initial_review"
    review_epoch = STOPPING["no_feasible_review_epoch"]
    if (epoch >= review_epoch and progress["first_feasible_epoch"] is None
            and review_epoch not in execution.get("no_feasible_reviewed", [])):
        return "Paused", "no_feasible_review"
    if progress["early_stopped"]:
        return "Completed", "early_stopping"
    if epoch >= config["max_epochs"]:
        return ("Completed", "maximum_epochs") if progress["best_point"] else ("Ended", "no_feasible_candidate")
    if execution.get("pause_after_epoch") is not None and epoch >= execution["pause_after_epoch"]:
        return "Paused", "execution_budget"
    return "Running", None
