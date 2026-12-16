"""Build a single reproducible, output-free E02/E06 Colab package."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from e01_colab_package import MANIFEST, digest, verify_install


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "1.0.0"
PACKAGE = f"irstd-supplementary-colab-v{VERSION}.zip"
NOTEBOOKS = ("02_Preprocessing.ipynb", "05_UNet.ipynb", "07_SegFormer.ipynb", "08_YOLO.ipynb",
             "30_E02_YOLO_Baseline.ipynb")
MODULES = ("e01_colab_data.py", "e01_colab_manual.py", "e01_colab_package.py", "e01_colab_launch.py",
           "e01_colab_registry.py", "e01_colab_remote.py", "e01_colab_requirements.txt", "e01_full_training.py",
           "e01_full_checkpoints.py", "e01_full_policy.json", "e01_full_protocol.py", "training_state.py",
           "pilot_data.py", "model_reporting.py", "supplementary_training.py", "supplementary_benchmark.py",
           "supplementary_config.json", "e02_yolo_transfer.py", "segformer_transfer.py")
INPUTS = ("data/processed/irdst_real_splits.csv", "data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv",
          "data/processed/irdst_pilot_s2026.csv", "data/processed/irdst_e01_gpu_benchmark_samples_v1.csv")
SOURCE_ASSETS = {
    "data/raw/IRDST/IRDST_real.rar": {
        "sha256": "827b51b14527384c7784e68d425d881fc703f67ab37e0245d2a2ad89791b0f3b", "bytes": 4945363546},
    "models/yolo26n-coco-v8.4.0.pt": {
        "sha256": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef", "bytes": 5544453},
    "mit-b0-imagenet1k-e60a9a0.bin": {
        "sha256": "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc", "bytes": 14380029},
}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def build(destination, *, continuation=False, diagnostics=False):
    version = "1.1.1" if diagnostics else "1.1.0" if continuation else VERSION
    package = f"irstd-supplementary-colab-v{version}.zip"
    notebooks = NOTEBOOKS
    modules = MODULES
    assets = SOURCE_ASSETS
    inputs = INPUTS
    if continuation or diagnostics:
        notebooks = ("02_Preprocessing.ipynb", "07_SegFormer.ipynb")
        modules = tuple(name for name in MODULES if name not in
                        {"e02_yolo_transfer.py", "supplementary_benchmark.py", "e01_colab_requirements.txt"})
        modules += ("segformer_bn.py", "segformer_full_training.py", "e06_continuation.py",
                    "e06_continuation_requirements.txt")
        lineage = "outputs/supplementary/E06/E06_CONTINUATION_LINEAGE.json"
        approved = json.loads((PROJECT / lineage).read_text(encoding="utf-8"))["evaluation"]
        inputs = (*INPUTS[:3], lineage, approved["path"], approved["buffer_path"])
        assets = {name: record for name, record in SOURCE_ASSETS.items() if name.endswith(".rar")}
        if diagnostics:
            modules += ("e06_session.py",)
            inputs += ("outputs/supplementary/E06/E06_DIAGNOSTIC_RELEASE.json",)
    destination.mkdir(parents=True, exist_ok=True)
    names = ["EXPERIMENT_PROTOCOL.md", *inputs, *(f"notebooks/{name}" for name in modules)]
    files = {name: (PROJECT / name).read_bytes() for name in names}
    for name in notebooks:
        path = f"notebooks/{name}"
        notebook = json.loads((PROJECT / path).read_text(encoding="utf-8-sig"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                cell.update(outputs=[], execution_count=None)
            cell["metadata"] = {}
        notebook["metadata"] = {}
        files[path] = json_bytes(notebook)
    for relative, record in assets.items():
        source = PROJECT / (relative if relative.startswith("data/") else f"data/{relative}")
        if source.stat().st_size != record["bytes"] or (not relative.endswith(".rar")
                and digest(source) != record["sha256"]):
            raise ValueError(f"Local external input differs: {relative}")
    manifest = {"version": version, "package": package, "required_inputs": assets, "files": {
        name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        for name, content in files.items()}}
    files[MANIFEST] = json_bytes(manifest)
    with TemporaryDirectory(dir=destination, prefix=".verify-") as temporary:
        temporary = Path(temporary)
        candidate = temporary / package
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, content in sorted(files.items()):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        checksum = digest(candidate)
        verify_install(candidate, checksum, temporary / "readback", version=version, package=package)
        bundle = destination / package
        if bundle.exists() and digest(bundle) != checksum:
            raise FileExistsError("A different verified package already uses this version.")
        candidate.replace(bundle)
    (destination / MANIFEST).write_bytes(files[MANIFEST])
    (destination / f"{package}.sha256").write_text(f"{checksum}  {package}\n", encoding="ascii")
    return {"sha256": checksum, "bytes": bundle.stat().st_size, "verified_files": len(files) - 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    release = parser.add_mutually_exclusive_group()
    release.add_argument("--e06-continuation", action="store_true")
    release.add_argument("--e06-diagnostics", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.destination, continuation=args.e06_continuation,
                           diagnostics=args.e06_diagnostics)))
