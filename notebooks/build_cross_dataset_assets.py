"""Build the v2 transport package from the verified original and four frozen CSVs."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PROJECT = Path(__file__).resolve().parents[1]
RELEASE = PROJECT / "outputs/cross_dataset_evaluation_preparation/colab"
FROZEN_NAME = "37_Cross_Dataset_Evaluation_Frozen.json"
FROZEN_SHA256 = "f14e353ba8e3a7137fef6992b35f0ed71764fc5a7bafc2d252319de17a2e3e33"
PACKAGE_NAME = "37_Cross_Dataset_Evaluation_Assets_v2.zip"
MANIFEST_NAME = "37_Cross_Dataset_Evaluation_Assets_v2.json"
OFFICIAL_RELEASE = PROJECT / "outputs/final_test_preparation/colab"
DEPENDENCIES = (
    "data/processed/irdst_real_splits.csv",
    "data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv",
    "data/processed/irdst_e01_gpu_benchmark_samples_v1.csv",
    "data/processed/irdst_pilot_s2026.csv",
)


def file_record(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify_members(package, records):
    with ZipFile(package) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(records):
            raise ValueError(f"Missing, unexpected, or duplicate ZIP members in {package.name}.")
        for name, record in records.items():
            if file_record(archive.read(name)) != record:
                raise ValueError(f"ZIP member differs: {name}")


def build():
    frozen_bytes = (PROJECT / "results/cross_dataset" / FROZEN_NAME).read_bytes()
    if file_record(frozen_bytes)["sha256"] != FROZEN_SHA256:
        raise ValueError("Original frozen configuration SHA-256 differs.")
    frozen = json.loads(frozen_bytes)
    original = frozen["assets"]
    original_path = RELEASE / original["filename"]
    if file_record(original_path.read_bytes()) != {key: original[key] for key in ("bytes", "sha256")}:
        raise ValueError("Original assets archive differs.")
    original_records = original["files"]
    verify_members(original_path, original_records)

    official_ref = frozen["official_test"]["checkpoint_archive"]
    official_path = OFFICIAL_RELEASE / Path(official_ref["path"]).name
    with official_path.open("rb") as source:
        if (official_path.stat().st_size != official_ref["bytes"]
                or hashlib.file_digest(source, "sha256").hexdigest() != official_ref["sha256"]):
            raise ValueError("Frozen Official Test archive differs.")
    with ZipFile(official_path) as archive:
        dependencies = {name: archive.read(name) for name in DEPENDENCIES}
    added_records = {name: file_record(data) for name, data in dependencies.items()}
    if original_records.keys() & added_records.keys():
        raise ValueError("A transitive dependency already exists in the original package.")
    with ZipFile(original_path) as archive:
        payloads = {name: archive.read(name) for name in original_records}
    official = json.loads(payloads["official/frozen_configuration.json"])
    for name, key in zip(DEPENDENCIES[:2], ("parent_sha256", "overlay_sha256"), strict=True):
        if added_records[name]["sha256"] != official["dataset"][key]:
            raise ValueError(f"Supplementary and Official Test provenance disagree for {name}.")
    for name, data in dependencies.items():
        if (PROJECT / name).read_bytes() != data:
            raise ValueError(f"Source dependency differs: {name}")
        payloads[name] = data

    records = original_records | added_records
    with TemporaryDirectory(dir=RELEASE, prefix=".assets-v2-") as temp:
        candidate = Path(temp) / PACKAGE_NAME
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(payloads.items()):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        verify_members(candidate, records)
        manifest = {
            "version": 2,
            "configuration_sha256": FROZEN_SHA256,
            "original_assets_sha256": original["sha256"],
            "dependency_source_archive": official_ref,
            "transitive_dependencies": added_records,
            "assets": {"filename": PACKAGE_NAME, **file_record(candidate.read_bytes()), "files": records},
        }
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        deliverables = {RELEASE / PACKAGE_NAME: candidate.read_bytes(), RELEASE / MANIFEST_NAME: manifest_bytes}
        for path, data in deliverables.items():
            if path.exists() and path.read_bytes() != data:
                raise FileExistsError(f"A different release already exists at {path}.")
        for path, data in deliverables.items():
            if path.exists():
                continue
            staged = Path(temp) / f"{path.name}.new"
            staged.write_bytes(data)
            staged.rename(path)
    return {"archive": manifest["assets"]["sha256"], "manifest": file_record(manifest_bytes)["sha256"],
            "verified_members": len(records)}


if __name__ == "__main__":
    print(json.dumps(build()))
