"""Bounded CPU acceptance on synthetic images for the pinned official E02 transfer."""

import argparse
import ast
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "notebooks"))


def smoke():
    start = time.perf_counter()
    with TemporaryDirectory(prefix="e02-coco-smoke-") as settings:
        previous = {key: os.getenv(key) for key in ("YOLO_CONFIG_DIR", "YOLO_AUTOINSTALL", "YOLO_OFFLINE")}
        os.environ.update(YOLO_CONFIG_DIR=settings, YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
        try:
            return run_smoke(start)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def run_smoke(start):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    import ultralytics
    from tqdm.auto import tqdm
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load
    from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

    import e01_full_protocol as protocol
    import e02_yolo_transfer as transfer
    import training_state as training

    assert ultralytics.__version__ == "8.4.214"
    torch.set_num_threads(2)
    scope = globals() | locals() | {
        "PAD_MULTIPLE": 32, "FLIP_PROBABILITY": 0.5, "BASELINE": "Y02", "SEED": 2026,
        "FUTURE_EPOCHS": 50, "MODELS": {"Y02": {"base_yaml": "yolo26-p2.yaml"}},
        "SCORE_FLOOR": 0.001, "MAX_DETECTIONS": 300,
    }
    sources = {
        "02_Preprocessing.ipynb": {
            "binarize_mask", "normalize_intensity", "maybe_flip", "pad_window", "padded_shape",
        },
        "08_YOLO.ipynb": {
            "mask_annotations", "flip_edge_boxes", "normalize_boxes", "denormalize_boxes", "prepare_sample",
            "collate_detection", "build_model", "detection_criterion", "float_predictions", "detection_loss",
            "decode_detection_branch", "decode_one2one", "filter_detections", "create_optimizer", "training_criterion",
            "detector_training_terms", "update_detector_totals", "detection_device_batch",
            "apply_accumulated_gradients", "train_epoch",
        },
    }
    for notebook, wanted in sources.items():
        path = PROJECT / "notebooks" / notebook
        cells = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
        definitions = []
        for cell in cells:
            if cell["cell_type"] == "code":
                definitions.extend(node for node in ast.parse("".join(cell["source"])).body
                                   if isinstance(node, ast.FunctionDef) and node.name in wanted)
        assert {node.name for node in definitions} == wanted
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)

    model = scope["build_model"]()
    scratch_stem = model.model[0].conv.weight.detach().clone()
    native_p2_bias = model.model[-1].one2one_cv2[0][-1].bias.detach().clone()
    audit = transfer.initialize_coco(model, PROJECT / transfer.COCO_RELATIVE_PATH)
    assert not torch.equal(model.model[0].conv.weight, scratch_stem)
    assert torch.equal(model.model[-1].one2one_cv2[0][-1].bias, native_p2_bias)
    assert audit["tensor_values_verified"] and audit["transferred_parameter_count"] > 0
    assert audit["total_parameter_count"] == 2_515_688

    def sample(shape, flip, key):
        image = np.arange(math.prod(shape), dtype=np.int64).reshape(shape).astype(np.uint8)
        mask = np.zeros(shape, dtype=np.uint8)
        mask[16:20, 17:22] = 255
        return scope["prepare_sample"](image, mask, {"image_id": key}, split="Train", augment=flip,
                                       rng=SimpleNamespace(random=lambda: 0.0))

    batch = scope["collate_detection"]([sample((59, 79), True, "flipped"), sample((47, 61), False, "plain")])
    assert batch["img"].shape == (2, 1, 64, 96)
    assert [tuple(row["batch_padding_bottom_right"]) for row in batch["metadata"]] == [(0, 0), (0, 32)]
    expected = torch.tensor([[57, 16, 62, 20], [17, 16, 22, 20]], dtype=torch.float32)
    assert torch.allclose(scope["denormalize_boxes"](batch["bboxes"], 64, 96), expected, atol=1e-5, rtol=0)
    known = torch.cat((expected, torch.full((2, 1), 0.9)), dim=1).unsqueeze(1)
    detections = scope["filter_detections"](known, batch["metadata"])
    for detection, target in zip(detections, batch["targets"], strict=True):
        np.testing.assert_array_equal(detection["boxes"], target["boxes"])
        np.testing.assert_array_equal(detection["centers"], target["centers"])

    config = {"learning_rate": 0.001, "weight_decay": 0.0005, "optimizer": {"betas": (0.9, 0.999), "eps": 1e-8},
              "scheduler": protocol.POLICY["scheduler"], "amp": False, "amp_initial_scale": 128.0,
              "pin_memory": False, "accumulation_steps": 2}
    optimizer, scheduler, scaler = scope["create_optimizer"](model, config)
    criterion = scope["training_criterion"](model)
    initial_stem = model.model[0].conv.weight.detach().clone()
    losses, _, updates, overflows = scope["train_epoch"](
        model, [batch, batch], optimizer, scaler, torch.device("cpu"), config, criterion,
    )
    assert updates == 1 and overflows == 0 and all(math.isfinite(value) for value in losses.values())
    assert not torch.equal(model.model[0].conv.weight, initial_stem)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    with torch.inference_mode():
        _, raw = model.eval()(batch["img"])
        decoded = scope["decode_one2one"](model, raw)
        assert decoded.shape == (2, 510, 5) and torch.isfinite(decoded).all()
        assert ((decoded[..., -1] >= 0) & (decoded[..., -1] <= 1)).all()
        scope["filter_detections"](decoded, batch["metadata"])

    buffer = io.BytesIO()
    saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "scaler": scaler.state_dict(), "initialization": audit["identity"]}
    torch.save(saved, buffer)
    buffer.seek(0)
    recovered = torch.load(buffer, weights_only=True)
    restored = scope["build_model"]()
    restored.load_state_dict(recovered["model"], strict=True)
    restored_optimizer, restored_scheduler, restored_scaler = scope["create_optimizer"](restored, config)
    restored_optimizer.load_state_dict(recovered["optimizer"])
    restored_scheduler.load_state_dict(recovered["scheduler"])
    restored_scaler.load_state_dict(recovered["scaler"])
    assert all(torch.equal(tensor, restored.state_dict()[key]) for key, tensor in saved["model"].items())
    optimizer_roundtrip = restored_optimizer.state_dict()
    assert optimizer_roundtrip["param_groups"] == saved["optimizer"]["param_groups"]
    assert optimizer_roundtrip["state"].keys() == saved["optimizer"]["state"].keys()
    for parameter, state in saved["optimizer"]["state"].items():
        assert all(torch.equal(tensor, optimizer_roundtrip["state"][parameter][key]) for key, tensor in state.items())
    assert restored_scheduler.state_dict() == saved["scheduler"]
    assert restored_scaler.state_dict() == saved["scaler"]
    assert recovered["initialization"] == audit["identity"]

    return audit, {
        "status": "passed", "device": "cpu", "precision": "FP32", "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__, "synthetic_images": 2, "frames_processed": 4,
        "disposable_optimizer_attempts": updates + overflows, "disposable_optimizer_updates": updates,
        "disposable_skipped_updates": overflows, "scientific_optimizer_updates": 0,
        "losses": losses, "gradient_finiteness_checked_by_native_loop": True,
        "padded_tensor_shape": list(batch["img"].shape), "decoded_shape": list(decoded.shape),
        "bbox_flip_padding_undo_verified": True, "checkpoint_roundtrip_verified": True,
        "checkpoint_bytes": len(buffer.getbuffer()), "wall_seconds": time.perf_counter() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-directory", type=Path)
    output = parser.parse_args().report_directory
    audit, result = smoke()
    if output:
        output.mkdir(parents=True, exist_ok=True)
        for name, data in (("coco_transfer_audit.json", audit), ("coco_transfer_cpu_smoke.json", result)):
            (output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
