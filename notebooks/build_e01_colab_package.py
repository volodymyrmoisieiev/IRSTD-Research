"""Build the shared deterministic E01 package from an explicit source allowlist."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from e01_colab_package import MANIFEST, PACKAGE, VERSION, digest, verify_install
from e01_full_training import notebook_selection


PROJECT = Path(__file__).resolve().parents[1]
MODELS = {"unet": "05_UNet.ipynb", "dnanet": "06_DNANet.ipynb", "segformer": "07_SegFormer.ipynb"}
PYTHON_FILES = ("e01_full_training", "e01_full_checkpoints", "e01_full_protocol", "training_state",
                "segformer_bn", "segformer_full_training",
                "model_reporting", "pilot_data", "run_experiments", "e01_colab_package", "e01_colab_data",
                "e01_colab_launch", "e01_colab_manual", "e01_colab_registry", "e01_colab_remote", "e01_colab_preflight")
COPY = (*[f"notebooks/{name}.py" for name in PYTHON_FILES], "notebooks/e01_full_policy.json",
        "notebooks/e01_colab_requirements.txt", "notebooks/e01_colab_requirements_postgres.txt", "notebooks/e01_colab_registry.sql",
        "data/processed/irdst_real_splits.csv", "data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv",
        "data/processed/irdst_pilot_s2026.csv", "tests/test_e01_full_training.py",
        "tests/test_training_diagnostics.py", "tests/test_e01_colab_integration.py")
DIAGNOSTIC_CELLS = {"imports", "source-context", "checkpoint-verification", "runtime-records",
                    "predict-checkpoint", "cache-and-device"}
DIAGNOSTIC_MODEL_EXTRAS = {"SEED", "load_final_frame", "IRDSTDataset", "make_loader"}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def kernel_assets():
    all_assets = {}
    for model, filename in MODELS.items():
        for path, tree, _ in notebook_selection(PROJECT / "notebooks" / filename, model):
            if path.name == filename:
                contents = json.loads(path.read_text(encoding="utf-8"))
                extras = []
                for cell in contents["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    for statement in ast.parse("".join(cell["source"])).body:
                        for node in statement.body if isinstance(statement, ast.If) else [statement]:
                            name = (node.name if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                                    else getattr(node.targets[0], "id", None) if isinstance(node, ast.Assign)
                                    else None)
                            if name in DIAGNOSTIC_MODEL_EXTRAS:
                                extras.append(node)
                tree.body.extend(extras)
            notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {},
                        "cells": [{"id": "definitions", "cell_type": "code", "execution_count": None,
                                   "metadata": {}, "outputs": [], "source": ast.unparse(tree).splitlines(keepends=True)}]}
            all_assets[path.relative_to(PROJECT).as_posix()] = json_bytes(notebook)
    name = "notebooks/10_Training_Diagnostics.ipynb"
    notebook = json.loads((PROJECT / name).read_text(encoding="utf-8"))
    notebook["metadata"] = {}
    notebook["cells"] = [
        {**cell, "outputs": [], "execution_count": None, "metadata": {}}
        for cell in notebook["cells"] if cell.get("id") in DIAGNOSTIC_CELLS
    ]
    all_assets[name] = json_bytes(notebook)
    # The selected legacy diagnostic cells use this presence check.
    all_assets["EXPERIMENT_PROTOCOL.md"] = (PROJECT / "EXPERIMENT_PROTOCOL.md").read_bytes()
    return all_assets


def build(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = {name: (PROJECT / name).read_bytes() for name in COPY} | kernel_assets()
    manifest = {"version": VERSION, "package": PACKAGE, "files": {
        name: {"bytes": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}
        for name, contents in sorted(files.items())
    }}
    files[MANIFEST] = json_bytes(manifest)
    bundle = destination / PACKAGE
    with TemporaryDirectory(dir=destination, prefix=".package-") as temporary:
        temporary = Path(temporary)
        candidate = temporary / PACKAGE
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, contents in sorted(files.items()):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, contents, compress_type=ZIP_DEFLATED, compresslevel=9)
        checksum = digest(candidate)
        verify_install(candidate, checksum, temporary / "verified")
        if bundle.exists() and digest(bundle) != checksum:
            raise FileExistsError("This version already points at different package bytes. Bump its version.")
        candidate.replace(bundle)
    (destination / MANIFEST).write_bytes(files[MANIFEST])
    (destination / f"{PACKAGE}.sha256").write_text(f"{checksum}  {PACKAGE}\n", encoding="ascii", newline="\n")
    return {"package": PACKAGE, "version": VERSION, "sha256": checksum, "bytes": bundle.stat().st_size,
            "files": len(files) - 1, "builder_zlib": __import__("zlib").ZLIB_RUNTIME_VERSION}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path,
                        default=PROJECT / "outputs/full_training_preparation/colab_packaging" / f"v{VERSION}")
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.destination), indent=2))
