import argparse
import gzip
import hashlib
import json
from statistics import median

import cv2
import numpy as np
import torch
from PIL import Image

from .images import detection_view, read_image
from .inference import ImageInference
from .registry import OUTPUTS, PROJECT, RELEASE, ModelRegistry, read_json


TRAIN_IMAGES = PROJECT / "data/raw/IRDST/IRDST_real/images/train"
HOLDOUT_IDS = ("00000009", "00000714", "00011611")
MULTIPLE_TARGETS = "00002846"


def model_state(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def hook_count(model):
    return sum(len(module._forward_hooks) for module in model.modules())


def archived_holdout(checkpoint, threshold):
    path = RELEASE / "checkpoints" / checkpoint / "holdout/per_object.jsonl.gz"
    keys = {f"train/{id}" for id in HOLDOUT_IDS}
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = map(json.loads, file)
        return {row["image_key"].split("/")[1]: row for row in rows
                if row["tolerance_px"] == 3 and row["threshold"] == threshold and row["image_key"] in keys}


def image_input_checks(directory):
    array = np.arange(96, dtype=np.uint8).reshape(8, 12)
    for extension in ("png", "jpg", "bmp", "tiff"):
        path = directory / f"grayscale.{extension}"
        Image.fromarray(array).save(path)
        original, gray = read_image(path)
        assert original.shape == gray.shape == array.shape
        if extension != "jpg":
            np.testing.assert_array_equal(gray, array)
    color = np.stack((array, 255 - array, array), axis=-1)
    path = directory / "rgb.png"
    Image.fromarray(color).save(path)
    original, gray = read_image(path)
    np.testing.assert_array_equal(original, color)
    np.testing.assert_array_equal(gray, np.asarray(Image.fromarray(color).convert("L")))
    for filename in ("thermal16.png", "thermal16.tiff"):
        Image.fromarray(array.astype(np.uint16) * 256).save(directory / filename)
    assert cv2.imwrite(str(directory / "rgb16.png"), color.astype(np.uint16) * 256)
    (directory / "corrupt.png").write_bytes(b"invalid image")
    for filename, error in (("thermal16.png", "High-bit-depth"), ("thermal16.tiff", "High-bit-depth"),
                            ("rgb16.png", "High-bit-depth"), ("corrupt.png", "could not be decoded")):
        try:
            read_image(directory / filename)
        except ValueError as exc:
            assert error in str(exc), exc
        else:
            raise AssertionError(f"Invalid image accepted: {filename}")


def run_smoke(device):
    registry = ModelRegistry()
    backend = ImageInference(registry, device)
    directory = OUTPUTS / "smoke"
    directory.mkdir(parents=True, exist_ok=True)
    image_input_checks(directory)
    authorized = read_json(RELEASE / "full_holdout_cache.json")["files"]
    for id in HOLDOUT_IDS:
        filename = f"{id}.png"
        image = TRAIN_IMAGES / filename
        backend.frozen["verify_file"](image, authorized[f"images/train/{filename}"])
    samples = {id: read_image(TRAIN_IMAGES / f"{id}.png")[1] for id in (*HOLDOUT_IDS, MULTIPLE_TARGETS)}
    assert [samples[id].shape for id in HOLDOUT_IDS] == [(480, 720), (696, 934), (742, 992)]
    samples["flat"] = np.zeros_like(samples[HOLDOUT_IDS[0]])
    empty_cam_count = 0
    counts = set()
    report = []
    for checkpoint_id, checkpoint in registry.checkpoints.items():
        backend.frozen["verify_file"](checkpoint.path, checkpoint.record)
        for alias in checkpoint.record["aliases"]:
            assert registry.select(checkpoint.record["model"], alias) is checkpoint
        predictions = {id: backend.predict(image, checkpoint) for id, image in samples.items()}
        model = backend._model
        state = model_state(model)
        hooks = hook_count(model)
        assert all(not module.training for module in model.modules())
        archive_delta = {}
        archived = archived_holdout(checkpoint_id, checkpoint.threshold)
        assert set(archived) == set(HOLDOUT_IDS)
        for id, image in samples.items():
            prediction = predictions[id]
            counts.add(len(prediction.boxes))
            height, width = image.shape
            assert prediction.boxes.shape == (len(prediction.boxes), 4)
            assert (prediction.boxes[:, :2] >= -0.5).all()
            assert (prediction.boxes[:, 2:] <= (width - 0.5, height - 0.5)).all()
            assert (prediction.boxes[:, 2:] > prediction.boxes[:, :2]).all()
            assert detection_view(image, prediction).shape == (height, width, 3)
            architecture = checkpoint.record["architecture"]
            raw, _ = backend.frozen["infer"](model, image, backend.device, architecture, backend._yolo, "smoke")
            if architecture == "yolo":
                assert prediction.probabilities is prediction.mask is None
                expected = backend.frozen["detector_at"](raw, checkpoint.threshold)
                np.testing.assert_array_equal(prediction.scores, expected["scores"])
                np.testing.assert_array_equal(prediction.grid_indices, expected["grid_indices"])
            else:
                assert prediction.scores is prediction.grid_indices is None
                assert prediction.probabilities.shape == prediction.mask.shape == image.shape
                assert np.isfinite(prediction.probabilities).all()
                assert ((0 <= prediction.probabilities) & (prediction.probabilities <= 1)).all()
                np.testing.assert_array_equal(prediction.probabilities, raw)
                np.testing.assert_array_equal(prediction.mask, raw >= checkpoint.threshold)
                expected = backend.frozen["components"](raw >= checkpoint.threshold)
            np.testing.assert_array_equal(prediction.boxes, expected["boxes"])
            if id in archived:
                boxes = np.asarray(archived[id]["predicted_boxes_xyxy"]).reshape(-1, 4)
                np.testing.assert_allclose(prediction.boxes, boxes, atol=0.01, rtol=0)
                delta = {"local_count": len(prediction.boxes), "l4_count": len(boxes),
                         "max_coordinate_delta_px": float(np.max(np.abs(prediction.boxes - boxes), initial=0))}
                if prediction.scores is not None:
                    archived_scores = archived[id]["predicted_scores"]
                    np.testing.assert_allclose(prediction.scores, archived_scores, atol=0.0001, rtol=0)
                    np.testing.assert_array_equal(prediction.grid_indices, archived[id]["grid_indices"])
                    delta["max_score_delta"] = float(np.max(np.abs(prediction.scores - archived_scores), initial=0))
                archive_delta[id] = delta
            if not len(prediction.boxes):
                result = backend.explain(image, checkpoint, prediction)
                assert result.heatmap is result.milliseconds is None
                empty_cam_count += 1

        cam_id = next(id for id in (HOLDOUT_IDS[-1], *samples) if len(predictions[id].boxes))
        cam = backend.explain(samples[cam_id], checkpoint, predictions[cam_id])
        assert cam.heatmap is not None, cam.message
        assert cam.heatmap.shape == samples[cam_id].shape
        assert np.isfinite(cam.heatmap).all() and cam.heatmap.min() == 0 and cam.heatmap.max() == 1
        assert hook_count(model) == hooks and model_state(model) == state
        assert all(not module.training for module in model.modules())
        assert all(parameter.grad is None for parameter in model.parameters())

        latencies, live_allocations, peaks = [], [], []
        for _ in range(4):
            prediction = backend.predict(samples[HOLDOUT_IDS[-1]], checkpoint)
            latencies.append(prediction.milliseconds)
            if backend.device.type == "cuda":
                peaks.append(prediction.peak_mib)
                live_allocations.append(torch.cuda.memory_allocated(backend.device))
        assert len(set(live_allocations[1:])) <= 1, live_allocations
        record = {"checkpoint": checkpoint_id, "epoch": checkpoint.record["epoch"],
                  "threshold": checkpoint.threshold, "sha256": checkpoint.record["sha256"],
                  "largest_image_median_ms": round(median(latencies[1:]), 2),
                  "largest_image_peak_allocated_mib": round(max(peaks), 2) if peaks else None,
                  "grad_cam_ms": round(cam.milliseconds, 2), "grad_cam_image": cam_id,
                  "grad_cam_target": cam.message, "detections": {id: len(p.boxes) for id, p in predictions.items()},
                  "l4_holdout": archive_delta}
        report.append(record)
        print(json.dumps(record), flush=True)
        del model  # A local reference must not keep the previous model resident.
    assert {0, 1} <= counts and max(counts) > 1 and empty_cam_count > 0
    (directory / f"{device}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run_smoke(parser.parse_args().device)
