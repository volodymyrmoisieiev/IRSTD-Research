"""Verified partial COCO initialization for the native E02 detector."""

import hashlib
import io
import json
from pathlib import Path

import torch


COCO_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
COCO_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
COCO_SIZE = 5_544_453
COCO_RELATIVE_PATH = Path("data/models/yolo26n-coco-v8.4.0.pt")
INITIALIZATION = "coco_partial"
INPUT_ADAPTATION = "sum_rgb_input_channel_weights_fp32"
MAPPING_SHA256 = "66daf6ff265814f9abe5ba4204ef90a0ad43f34edafbbde3fd5e3107ac6ee88e"

TRUNK = {target: target for target in range(17)} | {23: 17, 24: 18, 25: 19, 26: 20, 27: 21, 28: 22}
STEM = "model.0.conv.weight"
REGRESSION = {"cv2", "one2one_cv2"}
CLASSIFICATION = {"cv3", "one2one_cv3"}


def transfer_identity():
    return {
        "method": INITIALIZATION,
        "source_sha256": COCO_SHA256,
        "mapping_sha256": MAPPING_SHA256,
        "input_adaptation": INPUT_ADAPTATION,
        "native_class_towers": True,
    }


def initialize_coco(model, checkpoint_path):
    """Load the pinned asset only on fresh native initialization, and audit every tensor."""
    checkpoint = Path(checkpoint_path).read_bytes()
    if len(checkpoint) != COCO_SIZE or hashlib.sha256(checkpoint).hexdigest() != COCO_SHA256:
        raise ValueError("Expected the official Ultralytics v8.4.0 yolo26n.pt asset size and SHA-256.")
    # Ultralytics serializes a module object. Only unpickle these exact, hash-verified bytes.
    saved = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=False)
    released = saved.get("ema") or saved["model"]
    source_head, target_head = released.model[-1], model.model[-1]
    if (
        released.yaml["scale"] != "n"
        or source_head.nc != 80
        or target_head.nc != 1
        or source_head.f != [16, 19, 22]
        or target_head.f != [19, 22, 25, 28]
        or tuple(source_head.stride.tolist()) != (8, 16, 32)
        or tuple(target_head.stride.tolist()) != (4, 8, 16, 32)
        or source_head.reg_max != 1
        or target_head.reg_max != 1
        or not target_head.end2end
        or released.model[0].conv.in_channels != 3
        or model.model[0].conv.in_channels != 1
    ):
        raise ValueError("The source and destination do not match the verified YOLO26n to E02 graph.")
    for target_layer, source_layer in TRUNK.items():
        if type(model.model[target_layer]) is not type(released.model[source_layer]):
            raise ValueError(f"Incompatible YOLO module types at {source_layer} -> {target_layer}.")

    source = released.state_dict()
    native = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    full_state = native.copy()
    parameters = dict(model.named_parameters())
    seen_source = set()
    rows = []
    for key, tensor in sorted(native.items()):
        _, index, rest = key.split(".", maxsplit=2)
        layer = int(index)
        source_key = None
        action = "native_p2_graph"
        if layer in TRUNK:
            source_key = f"model.{TRUNK[layer]}.{rest}"
            action = "adapted" if key == STEM else "transferred"
        elif layer == 29:
            branch, level, suffix = rest.split(".", maxsplit=2)
            if branch not in REGRESSION | CLASSIFICATION:
                raise ValueError(f"Unrecognized E02 detection tensor: {key}.")
            if int(level) > 0:
                source_key = f"model.23.{branch}.{int(level) - 1}.{suffix}"
                action = "native_class_tower" if branch in CLASSIFICATION else "transferred"

        if source_key is not None:
            if source_key not in source or source_key in seen_source:
                raise ValueError(f"Missing or multiply assigned source tensor: {source_key}.")
            seen_source.add(source_key)
        candidate = source.get(source_key)
        if action == "adapted":
            if candidate.shape != (16, 3, 3, 3) or tensor.shape != (16, 1, 3, 3):
                raise ValueError("Unexpected RGB stem shape.")
            full_state[key] = candidate.float().sum(dim=1, keepdim=True).to(tensor.dtype)
        elif action == "transferred":
            if candidate.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {source_key} -> {key}.")
            full_state[key] = candidate.to(tensor.dtype)
        rows.append({
            "target": key,
            "source": source_key,
            "action": action,
            "target_shape": list(tensor.shape),
            "source_shape": None if candidate is None else list(candidate.shape),
            "parameter_count": parameters[key].numel() if key in parameters else 0,
        })

    unexpected = sorted(set(source) - seen_source)
    if unexpected:
        raise ValueError(f"Unreviewed source tensors: {unexpected}.")
    mapping_sha256 = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if mapping_sha256 != MAPPING_SHA256:
        raise ValueError(f"YOLO state mapping differs from the verified mapping: {mapping_sha256}.")
    model.load_state_dict(full_state, strict=True)
    for key, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), full_state[key]):
            raise ValueError(f"YOLO loaded tensor failed exact FP32 or integer verification: {key}.")

    used = [row for row in rows if row["action"] in {"transferred", "adapted"}]
    transferred = sum(row["parameter_count"] for row in used)
    total = sum(parameter.numel() for parameter in parameters.values())
    return {
        "identity": transfer_identity(),
        "official_asset": {
            "url": COCO_URL, "sha256": COCO_SHA256, "bytes": COCO_SIZE,
            "source_yaml": released.yaml["yaml_file"], "checkpoint_version": saved["version"],
            "checkpoint_date": saved["date"], "license": saved["license"],
            "training_dataset": Path(saved["train_args"]["data"]).name,
            "training_ancestor": saved["train_args"]["model"],
        },
        "trunk_layer_map": {str(target): source_layer for target, source_layer in TRUNK.items()},
        "new_graph_layers": [17, 18, 19, 20, 21, 22],
        "transferred_parameter_count": transferred,
        "total_parameter_count": total,
        "transferred_parameter_percent": 100 * transferred / total,
        "missing_source_keys_for_target": [row["target"] for row in rows if row["source"] is None],
        "unexpected_source_keys": unexpected,
        "unused_class_source_keys": [row["source"] for row in rows if row["action"] == "native_class_tower"],
        "incompatible_shapes_left_native": [row for row in rows if row["action"] == "native_class_tower"
                                            and row["source_shape"] != row["target_shape"]],
        "tensor_values_verified": True,
        "tensors": rows,
    }
