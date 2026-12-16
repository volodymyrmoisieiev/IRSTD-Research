"""Approved Full Train BatchNorm moments for native SegFormer evaluation."""

from contextlib import contextmanager
from copy import deepcopy

import torch

from e01_full_protocol import fingerprint
from training_state import rng_state, restore_rng


METHOD = "segformer-full-train-bn8-v1"
NORM = "decoder.fusion.1"
BUFFERS = (f"{NORM}.running_mean", f"{NORM}.running_var")
TRAIN_IDS = ("00019800", "00030088", "00026852", "00027128",
             "00007703", "00032216", "00028091", "00013504")


def evaluation_record(buffers, epoch, spatial_count, source):
    return {"method": METHOD, "epoch": epoch, "full_train_ids": list(TRAIN_IDS),
            "spatial_count_per_channel": spatial_count, "training_source": source,
            "buffers": buffers, "buffers_sha256": fingerprint(buffers)}


def validate_evaluation(record, model_state, epoch, parent):
    if (record["method"] != METHOD or record["full_train_ids"] != list(TRAIN_IDS)
            or record["epoch"] != epoch or record["training_source"] != parent
            or type(record["spatial_count_per_channel"]) is not int
            or record["spatial_count_per_channel"] <= 0
            or set(record["buffers"]) != set(BUFFERS)
            or fingerprint(record["buffers"]) != record["buffers_sha256"]):
        raise ValueError("SegFormer evaluation moments or training provenance differ.")
    overlay = {name: torch.tensor(record["buffers"][name], dtype=torch.float32) for name in BUFFERS}
    if (any(value.shape != model_state[name].shape or model_state[name].dtype != torch.float32
            or not value.isfinite().all() for name, value in overlay.items())
            or not (overlay[BUFFERS[1]] > 0).all()):
        raise ValueError("Invalid SegFormer evaluation buffer values.")
    return overlay


def evaluation_state(checkpoint):
    """Reconstruct the evaluated model state for inference from a verified checkpoint."""
    overlay = validate_evaluation(checkpoint["segformer_evaluation"], checkpoint["model"],
                                  checkpoint["epoch"], checkpoint["parent"])
    return checkpoint["model"] | overlay


@contextmanager
def recalibrated_copy(model, data, device, check_boundary):
    use_cuda = device.type == "cuda"
    before = rng_state(cuda=use_cuda)
    try:
        # Keep the training model and its optimizer out of the recalibration and validation path.
        isolated = deepcopy(model).cpu().eval()
        norms = [name for name, module in isolated.named_modules()
                 if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]
        norm = isolated.get_submodule(NORM)
        if norms != [NORM] or not isinstance(norm, torch.nn.SyncBatchNorm):
            raise ValueError("Unexpected SegFormer normalization layout.")
        indices = {image_id: index for index, image_id in enumerate(data["train_ids"])}
        if not all(image_id in indices for image_id in TRAIN_IDS):
            raise ValueError("The fixed eight IDs are required in Full Train.")
        count = 0
        mean = torch.zeros_like(norm.running_mean, dtype=torch.float64)
        m2 = torch.zeros_like(mean)

        def collect(_, inputs):
            nonlocal count
            activations = inputs[0].double()
            variance, batch_mean = torch.var_mean(activations, dim=(0, 2, 3), correction=0)
            size = activations.numel() // activations.shape[1]
            total = count + size
            delta = batch_mean - mean
            mean.add_(delta * (size / total))
            m2.add_(variance * size + delta.square() * (count * size / total))
            count = total

        handle = norm.register_forward_pre_hook(collect)
        try:
            with torch.inference_mode(), torch.autocast("cpu", enabled=False):
                for image_id in TRAIN_IDS:
                    check_boundary()
                    sample = data["train_sample"](indices[image_id], False)
                    isolated(sample["image"][None].float())
        finally:
            handle.remove()
        variance = (m2 / count).float()
        mean = mean.float()
        if not (mean.isfinite().all() and variance.isfinite().all() and (variance > 0).all()):
            raise ValueError("Recalibration must produce finite FP32 moments and positive variance.")
        with torch.no_grad():
            norm.running_mean.copy_(mean)
            norm.running_var.copy_(variance)
        yield isolated.to(device), dict(zip(BUFFERS, (mean.tolist(), variance.tolist()))), count
    finally:
        restore_rng(before, same_cuda=True, cuda=use_cuda, fallback_seed=None)
