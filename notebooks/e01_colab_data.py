"""Build a VM-local cache containing only frozen Full training roles."""

import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import e01_full_protocol as protocol
import pilot_data
import training_state as training


ARCHIVE_BYTES = 4_945_363_546
ARCHIVE_SHA256 = "827b51b14527384c7784e68d425d881fc703f67ab37e0245d2a2ad89791b0f3b"
EXTRACTED_UPPER_BYTES = 4_942_809_718
DISK_RESERVE = 2 * 1024**3
EXTRACTION_TIMEOUT_SECONDS = 7200
EXTRACTION_PROGRESS_SECONDS = 30
PARENT = Path("data/processed/irdst_real_splits.csv")
OVERLAY = Path("data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv")
ARCHIVE = Path("data/raw/IRDST/IRDST_real.rar")


def frozen_roles(project):
    return protocol.read_roles(Path(project) / PARENT, Path(project) / OVERLAY)


def mask_hashes(project, roles):
    allowed = {row["image_id"]: row for records in roles.values() for row in records}
    hashes = {}
    for row in pilot_data.load_manifest(Path(project) / pilot_data.MANIFEST):
        if row["image_id"] in allowed:
            original = allowed[row["image_id"]]
            if any(row[key] != original[key] for key in ("original_split", "pixel_sha256", "mask_path")):
                raise ValueError("Pilot mask evidence does not match the allowed parent row.")
            hashes[row["image_id"]] = row["mask_sha256"]
    return hashes


def verify_assets(cache, roles, mask_sha256, emit, *, capture=None):
    cache = protocol.verify_cache(cache, roles)
    rows = [row for role in sorted(protocol.TRAIN_ROLES) for row in protocol.authorized_records(roles, role)]
    for index, row in enumerate(rows, 1):
        image_path = protocol.cache_path(cache, row, "image_path")
        mask_path = protocol.cache_path(cache, row, "mask_path")
        shape = (int(row["image_height"]), int(row["image_width"]))
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            pixels, annotation = np.asarray(image), np.asarray(mask)
            if (image.format != "PNG" or mask.format != "PNG" or pixels.shape != shape
                    or annotation.shape != shape or pixels.dtype != np.uint8
                    or str(pixels.dtype) != row["image_dtype"]
                    or pilot_data.pixel_digest(pixels) != row["pixel_sha256"]
                    or ";".join(map(str, np.unique(annotation))) != row["mask_values"]
                    or np.count_nonzero(annotation) != int(row["mask_foreground_pixels"])):
                raise ValueError(f"Allowlisted image or mask metadata differs for {row['image_id']}.")
        known = mask_sha256.get(row["image_id"])
        if known or capture is not None:
            digest = training.manifest_digest(mask_path)
            if known and digest != known:
                raise ValueError(f"Known mask file SHA-256 differs for {row['image_id']}.")
            if capture is not None:
                capture[row["image_id"]] = digest
        if index % 1000 == 0 or index == len(rows):
            emit("cache_verified", frames=index, total=len(rows))
    return cache


def receipt_path(cache):
    return cache.with_name(cache.name + ".verified.json")


def verify_prepared_cache(cache, roles, known, emit, *, source_sha256=ARCHIVE_SHA256):
    cache = Path(cache)
    receipt = receipt_path(cache)
    if receipt.is_symlink() or not receipt.is_file():
        raise PermissionError("The cache needs a local receipt from verified allowlist extraction.")
    evidence = json.loads(receipt.read_text(encoding="utf-8"))
    hashes = evidence["mask_sha256"]
    if (evidence["archive_sha256"] != source_sha256 or evidence["roles_sha256"] != protocol.fingerprint(roles)
            or set(hashes) != {row["image_id"] for records in roles.values() for row in records}
            or any(hashes.get(image_id) != digest for image_id, digest in known.items())):
        raise ValueError("The VM-local allowlist receipt differs.")
    return verify_assets(cache, roles, hashes, emit)


def extract_selected(archive, destination, names, work, emit, *, tool="unrar",
                     extraction_timeout_seconds=EXTRACTION_TIMEOUT_SECONDS):
    batches = {}
    for name in sorted(names):
        match = re.fullmatch(r"(IRDST_real/(?:images|masks)/train/)([0-9]{5})[0-9]{3}\.png", name)
        if not match:
            raise ValueError(f"Invalid exact extraction member: {name}")
        folder, prefix = match.groups()
        members, filters = batches.setdefault(prefix, ([], set()))
        members.append(name.replace("/", os.sep))
        filters.add("-n" + (folder + prefix + "*.png").replace("/", os.sep))
    if not batches:
        raise ValueError("The RAR extraction allowlist is empty.")

    switches = ["-cfg-", "-p-"]
    listing = subprocess.run([tool, "lb", *switches, str(archive)], check=True, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=600).stdout
    counts = Counter(line.strip().replace("\\", "/") for line in listing.splitlines())
    if any(counts[name] != 1 for name in names):
        raise ValueError("The RAR is missing a required member or contains duplicates.")

    include = work / "allowed-members.txt"
    destination.mkdir()
    started = time.monotonic()
    deadline = started + extraction_timeout_seconds

    def report(event, batch):
        # Count staged files without opening them. A file can still be in progress.
        files = sum(len(files) for _, _, files in os.walk(destination))
        elapsed = time.monotonic() - started
        emit(event, batch=batch, batches=len(batches), extracted_files=files, total_files=len(names),
             elapsed_s=round(elapsed, 1), files_per_s=round(files / elapsed, 1) if elapsed else 0.0)
        return time.monotonic() + EXTRACTION_PROGRESS_SECONDS

    next_report = report("cache_extract_progress", 1)
    for batch, (members, filters) in enumerate(batches.values(), 1):
        # UnRAR applies -n filters before scanning positional arguments. The exact
        # @list remains required, including for excluded IDs sharing the prefix.
        include.write_text("\n".join(members) + "\n", encoding="ascii")
        args = [tool, "x", *switches, "-o-", "-ai", "-idq", *sorted(filters),
                str(archive), "@" + str(include), str(destination) + os.sep]
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(args, extraction_timeout_seconds)
        with subprocess.Popen(args, stdin=subprocess.DEVNULL) as process:
            try:
                while True:
                    now = time.monotonic()
                    if now >= deadline:
                        raise subprocess.TimeoutExpired(args, extraction_timeout_seconds)
                    if now >= next_report:
                        next_report = report("cache_extract_progress", batch)
                        continue
                    try:
                        status = process.wait(timeout=min(deadline, next_report) - now)
                    except subprocess.TimeoutExpired:
                        continue
                    if status:
                        raise subprocess.CalledProcessError(status, args)
                    break
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    report("cache_extract_complete", len(batches))


def prepare_cache(source, cache, roles, mask_sha256, emit, *, tool="unrar",
                  expected_size=ARCHIVE_BYTES, expected_sha=ARCHIVE_SHA256,
                  extraction_upper=EXTRACTED_UPPER_BYTES, extraction_timeout_seconds=EXTRACTION_TIMEOUT_SECONDS):
    if type(extraction_timeout_seconds) is not int or extraction_timeout_seconds <= 0:
        raise ValueError("extraction_timeout_seconds must be a positive integer.")
    source, cache = Path(source), Path(cache)
    started = time.monotonic()
    if cache.is_symlink():
        raise PermissionError("The cache root must be a VM-local directory.")
    if cache.exists():
        verify_prepared_cache(cache, roles, mask_sha256, emit, source_sha256=expected_sha)
        return {"reused": True, "elapsed_s": time.monotonic() - started}
    if source.stat().st_size != expected_size:
        raise ValueError("The existing archive size differs from the frozen source.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache = cache.absolute()
    if cache.resolve() != cache:
        raise PermissionError("The cache path must not traverse symlinks.")
    if shutil.disk_usage(cache.parent).free < expected_size + extraction_upper + DISK_RESERVE:
        raise OSError("Insufficient VM storage for the archive, selected assets and temporary headroom.")
    with training.run_lock(cache.parent / (cache.name + ".prepare")):
        if cache.exists():
            verify_prepared_cache(cache, roles, mask_sha256, emit, source_sha256=expected_sha)
            return {"reused": True, "elapsed_s": time.monotonic() - started}
        with TemporaryDirectory(dir=cache.parent, prefix=f".{cache.name}-stage-") as temporary:
            work = Path(temporary)
            local_archive = work / "source.rar"
            emit("cache_archive_copy", bytes=expected_size)
            shutil.copyfile(source, local_archive)
            if training.manifest_digest(local_archive) != expected_sha:
                raise ValueError("The frozen archive SHA-256 differs.")
            names = {f"IRDST_real/{protocol.cache_path(cache, row, field).relative_to(cache).as_posix()}"
                     for role in protocol.TRAIN_ROLES for row in protocol.authorized_records(roles, role)
                     for field in ("image_path", "mask_path")}
            dest = work / "selected"
            emit("cache_extract_selected", members=len(names), timeout_seconds=extraction_timeout_seconds)
            extract_selected(local_archive, dest, names, work, emit, tool=tool,
                             extraction_timeout_seconds=extraction_timeout_seconds)
            local_archive.unlink()
            candidate = dest / "IRDST_real"
            if set(dest.iterdir()) != {candidate} or candidate.is_symlink():
                raise PermissionError("Unexpected archive extraction layout.")
            hashes = {}
            verify_assets(candidate, roles, mask_sha256, emit, capture=hashes)
            training.write_json(receipt_path(cache), {"archive_sha256": expected_sha,
                                "roles_sha256": protocol.fingerprint(roles), "mask_sha256": hashes})
            candidate.rename(cache)
    return {"reused": False, "elapsed_s": time.monotonic() - started}
