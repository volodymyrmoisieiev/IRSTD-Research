import ast
import hashlib
import json
import os
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch

from .registry import ASSETS, OUTPUTS, PROJECT, verify_release_support


SUPPORT = (
    "02_Preprocessing.ipynb", "05_UNet.ipynb", "06_DNANet.ipynb", "07_SegFormer.ipynb", "08_YOLO.ipynb",
    "30_E02_YOLO_Baseline.ipynb", "e01_full_checkpoints.py", "e01_full_policy.json", "e01_full_protocol.py",
    "e01_full_training.py", "model_reporting.py", "pilot_data.py", "segformer_bn.py", "training_state.py",
)


def code_cells(notebook):
    return [(cell.get("id"), "".join(cell["source"]))
            for cell in json.loads(notebook)["cells"] if cell["cell_type"] == "code"]


def support_matches(member, local, original):
    actual, expected = code_cells(local), code_cells(original)
    if actual == expected:
        return True
    # Permit exactly one reviewed font-path substitution, pinned on both sides.
    return (member == "notebooks/02_Preprocessing.ipynb"
            and hashlib.sha256(json.dumps(expected).encode()).hexdigest() == "8071e7990dec96c88d142397a2346a724a7da99af3b3396f7cd66931341350c0"
            and hashlib.sha256(json.dumps(actual).encode()).hexdigest() == "a1f547f53fde84368cf1d6c7ed5f649d99227e9692e30ca86320b61b0fa40fd5")


def load_definitions(sources, filename, names, namespace):
    statements = []
    for source in sources:
        for node in ast.parse(source, filename=str(filename)).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                statements.append(node)
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                targets = target.elts if isinstance(target, ast.Tuple) else [target]
                if all(isinstance(item, ast.Name) and item.id in names for item in targets):
                    statements.append(node)
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(filename), "exec"), namespace)
    if missing := names - namespace.keys():
        raise ValueError(f"Frozen definitions missing from {filename.name}: {sorted(missing)}")


def load_frozen_functions(configuration):
    # A verified notebook is the source of the evaluation functions. No cells are run.
    notebook = PROJECT / "notebooks/27_All_Models_Final_Test_Colab.ipynb"
    _, cell = next(row for row in code_cells(notebook.read_bytes()) if "# Evaluation implementation\n" in row[1])
    source = cell.split("# Evaluation implementation\n", 1)[1].rstrip()
    if hashlib.sha256(source.encode()).hexdigest() != configuration["implementation_sha256"]:
        raise ValueError("Independent Test implementation differs from the frozen release.")

    if ASSETS.exists():
        verify_archive_support(configuration)
    else:
        verify_release_support()

    notebooks = str(PROJECT / "notebooks")
    if notebooks not in sys.path:
        sys.path.insert(0, notebooks)
    import e01_full_protocol as protocol
    import segformer_bn
    from e01_full_training import notebook_kernels

    names = {
        "MODEL_FILES", "sha256", "verify_file", "inspect_checkpoint", "load_model", "prepare_input", "postprocess",
        "synchronize", "infer", "components", "detector_at",
    }
    namespace = dict(Path=Path, hashlib=hashlib, time=time, np=np, torch=torch, cv2=cv2,
                     protocol=protocol, notebook_kernels=notebook_kernels, segformer_bn=segformer_bn)
    load_definitions([source], notebook, names, namespace)
    return namespace


def load_yolo_functions():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(OUTPUTS / "ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load
    from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

    namespace = dict(Path=Path, np=np, torch=torch, ultralytics=ultralytics, DetectionModel=DetectionModel,
                     yaml_model_load=yaml_model_load, DEFAULT_CFG_DICT=DEFAULT_CFG_DICT,
                     IterableSimpleNamespace=IterableSimpleNamespace)
    baseline = PROJECT / "notebooks/30_E02_YOLO_Baseline.ipynb"
    _, config = next(row for row in code_cells(baseline.read_bytes()) if row[0] == "e02-3")
    load_definitions([config], baseline, {"MODELS", "YAML_SHA256", "VERSIONS", "BASELINE", "SEED", "FUTURE_EPOCHS",
                                         "SCORE_FLOOR", "MAX_DETECTIONS", "OPERATING_THRESHOLD"}, namespace)
    yaml_file = namespace["MODELS"][namespace["BASELINE"]]["base_yaml"]
    yaml_path = Path(ultralytics.__file__).parent / "cfg/models/26" / yaml_file
    installed = {name: version(name) for name in namespace["VERSIONS"]}
    if installed != namespace["VERSIONS"] or hashlib.sha256(yaml_path.read_bytes()).hexdigest() != namespace["YAML_SHA256"]:
        raise RuntimeError(f"Pinned YOLO packages or architecture YAML differ. Installed packages: {installed}")

    notebook = PROJECT / "notebooks/08_YOLO.ipynb"
    load_definitions((cell for _, cell in code_cells(notebook.read_bytes())), notebook,
                     {"build_model", "float_predictions", "decode_detection_branch", "decode_one2one",
                      "filter_detections", "flip_edge_boxes"}, namespace)
    return namespace


def verify_archive_support(configuration):
    with ASSETS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != configuration["assets_sha256"]:
            raise ValueError("Independent Test asset bundle failed SHA-256 verification.")
    with zipfile.ZipFile(ASSETS) as archive:
        manifest = json.loads(archive.read("ASSET_MANIFEST.json"))
        if manifest["checkpoints"] != configuration["checkpoints"]:
            raise ValueError("Frozen checkpoint roster differs from the asset manifest.")
        for filename in SUPPORT:
            member = f"notebooks/{filename}"
            receipt = manifest["support_files"][member]
            local = (PROJECT / member).read_bytes()
            if (hashlib.sha256(local).hexdigest() != receipt["sha256"]
                    and (not member.endswith(".ipynb") or not support_matches(member, local, archive.read(member)))):
                raise ValueError(f"Frozen support implementation differs for {member}.")
