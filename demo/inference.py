import os
import threading
import time
from dataclasses import dataclass

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .frozen import load_frozen_functions, load_yolo_functions
from .registry import PROJECT


@dataclass
class Prediction:
    checkpoint_id: str
    boxes: np.ndarray
    scores: np.ndarray | None
    grid_indices: np.ndarray | None
    mask: np.ndarray | None
    probabilities: np.ndarray | None
    milliseconds: float
    peak_mib: float | None


@dataclass
class Explanation:
    heatmap: np.ndarray | None
    milliseconds: float | None
    message: str


class ImageInference:
    def __init__(self, registry, device="cuda"):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Relaunch with --device cpu to use the CPU explicitly.")
        self.device_label = (f"{torch.cuda.get_device_name(self.device)} · CUDA · FP32"
                             if self.device.type == "cuda" else "CPU · explicit fallback · FP32")
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        self.frozen = load_frozen_functions(registry.configuration)
        self._lock = threading.Lock()
        self._loaded_id = None
        self._model = None
        self._yolo = None

    def _load(self, checkpoint):
        row = checkpoint.record
        if row["id"] == self._loaded_id:
            return self._model
        self._model = self._loaded_id = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if row["architecture"] == "yolo" and self._yolo is None:
            self._yolo = load_yolo_functions()
        local = row | {"member": checkpoint.path.relative_to(PROJECT)}
        self._model, _ = self.frozen["load_model"](PROJECT, local, self.device, self._yolo)
        self._model.requires_grad_(False)
        self._loaded_id = row["id"]
        return self._model

    def _validate_image(self, image):
        if image.ndim != 2 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Inference expects a nonempty 8-bit grayscale image.")

    def predict(self, image, checkpoint):
        self._validate_image(image)
        row = checkpoint.record
        with self._lock:
            model = self._load(checkpoint)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            raw, timings = self.frozen["infer"](model, image, self.device, row["architecture"], self._yolo, "demo")
            post_start = time.perf_counter()
            if row["architecture"] == "yolo":
                detected = self.frozen["detector_at"](raw, checkpoint.threshold)
                mask = probabilities = None
            else:
                probabilities = raw
                mask = probabilities >= checkpoint.threshold
                detected = self.frozen["components"](mask)
            total_ms = 1000 * (timings[-1] + time.perf_counter() - post_start)
            peak = (torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else None)
        return Prediction(row["id"], detected["boxes"], detected["scores"], detected.get("grid_indices"),
                          mask, probabilities, total_ms, peak)

    def explain(self, image, checkpoint, prediction):
        self._validate_image(image)
        if prediction.checkpoint_id != checkpoint.record["id"]:
            raise ValueError("Grad-CAM requires predictions from the selected checkpoint.")
        if not len(prediction.boxes):
            return Explanation(None, None, "Grad-CAM is unavailable because no objects passed the frozen threshold.")

        with self._lock, torch.enable_grad():
            model = self._load(checkpoint)
            self.frozen["synchronize"](self.device)
            start = time.perf_counter()
            inputs = self.frozen["prepare_input"](image, self.device)
            cam, description = self._grad_cam(model, inputs, image.shape, checkpoint, prediction)
            self.frozen["synchronize"](self.device)
            milliseconds = 1000 * (time.perf_counter() - start)
        return Explanation(cam, milliseconds, description)

    @staticmethod
    def _grad_cam(model, inputs, shape, checkpoint, prediction):
        architecture = checkpoint.record["architecture"]
        grid_index = None
        if architecture == "yolo":
            grid_index = int(prediction.grid_indices[0])
            strides = (4, 8, 16, 32)
            height, width = inputs.shape[-2:]
            ends = np.cumsum([(height // stride) * (width // stride) for stride in strides])
            level = int(np.searchsorted(ends, grid_index, side="right"))
            layer = model.model[-1].get_submodule(checkpoint.architecture.grad_layer)[level][-2]
        else:
            layer = model.get_submodule(checkpoint.architecture.grad_layer)

        def capture(_module, _args, output):
            # The downstream gradient is sufficient for Grad-CAM and keeps early layers out of the graph.
            nonlocal activation
            activation = output.detach().requires_grad_(True)
            return activation

        activation = None
        height, width = shape
        with layer.register_forward_hook(capture):
            output = model(inputs)
            if grid_index is None:
                logits = output[-1] if architecture == "dnanet" else output
                region = torch.from_numpy(prediction.mask).to(logits.device)
                target = logits[0, 0, :height, :width][region].mean()
                description = "Grad-CAM target is the mean foreground logit over all detected pixels."
            else:
                raw = output[1]["one2one"]
                level_cells = [features.shape[-2] * features.shape[-1] for features in raw["feats"]]
                if list(ends) != list(np.cumsum(level_cells)):
                    raise RuntimeError("Unexpected YOLO feature grid for Grad-CAM.")
                target = raw["scores"][0, 0, grid_index]
                description = (f"Grad-CAM target is the highest-confidence detection's one-to-one logit "
                               f"(confidence {prediction.scores[0]:.3f}, stride {strides[level]}).")
            if activation is None or activation.ndim != 4 or not target.requires_grad:
                raise RuntimeError("Grad-CAM target is disconnected from the selected feature layer.")
            gradients, = torch.autograd.grad(target, activation)

        with torch.no_grad():
            if not all(torch.isfinite(tensor).all().item() for tensor in (target, activation, gradients)):
                raise RuntimeError("Grad-CAM produced nonfinite activations or gradients.")
            if not torch.count_nonzero(gradients).item():
                return None, "Grad-CAM found zero gradient for the selected target."
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0, :height, :width]
            low, high = cam.amin(), cam.amax()
            if high.item() <= low.item():
                return None, "Grad-CAM found no spatial variation in positive contributions for this target."
            return ((cam - low) / (high - low)).cpu().numpy(), description
