"""Initialize the existing single-channel MiT-B0 encoder from NVIDIA's ImageNet classifier."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch


MIT_B0_PROVENANCE = {
    "repository": "nvidia/mit-b0",
    "revision": "e60a9a037d1e59053ba06f2eff21344e9524176b",
    "url": "https://huggingface.co/nvidia/mit-b0/resolve/e60a9a037d1e59053ba06f2eff21344e9524176b/pytorch_model.bin",
    "sha256": "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc",
    "size_bytes": 14380029,
    "architecture": "SegformerForImageClassification, MiT-B0, 1000 classes",
    "dataset": "ImageNet-1K classification",
    "license": "NVIDIA Source Code License for SegFormer (research and evaluation only)",
    "license_url": "https://github.com/NVlabs/SegFormer/blob/master/LICENSE",
}
MIT_B0_INPUT_ADAPTATION = "rgb_kernel_channel_sum_keep_bias"


def _encoder_mapping():
    embedding = {
        "embedding.projection": "proj",
        "embedding.norm": "layer_norm",
    }
    block = {
        "attention_norm": "layer_norm_1",
        "attention.query": "attention.self.query",
        "attention.key_value": ("attention.self.key", "attention.self.value"),
        "attention.projection": "attention.output.dense",
        "ffn_norm": "layer_norm_2",
        "ffn.expand": "mlp.dense1",
        "ffn.spatial_mix": "mlp.dwconv.dwconv",
        "ffn.contract": "mlp.dense2",
    }
    reduction = {
        "attention.reduction": "attention.self.sr",
        "attention.reduction_norm": "attention.self.layer_norm",
    }
    source_prefix = "segformer.encoder"
    result = {}
    for stage in range(4):
        target_prefix = f"encoder.stages.{stage}"
        for suffix in ("weight", "bias"):
            for target, source in embedding.items():
                result[f"{target_prefix}.{target}.{suffix}"] = (
                    f"{source_prefix}.patch_embeddings.{stage}.{source}.{suffix}",
                )
            result[f"{target_prefix}.norm.{suffix}"] = (f"{source_prefix}.layer_norm.{stage}.{suffix}",)
            for depth in range(2):
                rules = block | (reduction if stage < 3 else {})
                for target, source in rules.items():
                    names = (source,) if isinstance(source, str) else source
                    result[f"{target_prefix}.blocks.{depth}.{target}.{suffix}"] = tuple(
                        f"{source_prefix}.block.{stage}.{depth}.{name}.{suffix}" for name in names
                    )
    return result


def initialize_mit_b0(model, checkpoint_path):
    """Load and verify all encoder tensors, preserving the native decoder state."""
    checkpoint_path = Path(checkpoint_path)
    with checkpoint_path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if digest != MIT_B0_PROVENANCE["sha256"] or checkpoint_path.stat().st_size != MIT_B0_PROVENANCE["size_bytes"]:
            raise ValueError(f"MiT-B0 checkpoint size or SHA-256 mismatch: {checkpoint_path.name}")
        checkpoint.seek(0)
        source = torch.load(checkpoint, map_location="cpu", weights_only=True)

    mapping = _encoder_mapping()
    original = model.state_dict()
    native = {name: value.clone() for name, value in original.items() if name.startswith("decoder.")}
    expected_sources = {name for names in mapping.values() for name in names}
    discarded = {"classifier.weight", "classifier.bias"}
    if set(original) - set(native) != set(mapping) or not native:
        raise ValueError("SegFormer state differs from the expected MiT-B0 encoder and native decoder.")
    missing_source = (expected_sources | discarded) - source.keys()
    unexpected_source = source.keys() - expected_sources - discarded
    if missing_source or unexpected_source:
        raise ValueError(f"MiT-B0 source keys differ. Missing {sorted(missing_source)}. Unexpected {sorted(unexpected_source)}.")

    restored = dict(native)
    entries = []
    for name, sources in sorted(mapping.items()):
        values = [source[key] for key in sources]
        value = values[0]
        action = "copy"
        if name == "encoder.stages.0.embedding.projection.weight":
            if value.shape != (32, 3, 7, 7) or original[name].shape != (32, 1, 7, 7):
                raise ValueError("MiT-B0 first projection does not match the expected RGB-to-IR shape.")
            value = value.sum(dim=1, keepdim=True)
            action = MIT_B0_INPUT_ADAPTATION
        elif len(values) == 2:
            value = torch.cat(values, dim=0)
            action = "concatenate_key_then_value"
        expected = original[name]
        if value.shape != expected.shape or value.dtype != expected.dtype or not torch.isfinite(value).all():
            raise ValueError(f"Incompatible MiT-B0 tensor {name}: source {value.shape}/{value.dtype}, "
                             f"destination {expected.shape}/{expected.dtype}.")
        restored[name] = value
        entries.append({"target": name, "sources": list(sources), "action": action,
                        "source_shapes": [list(tensor.shape) for tensor in values],
                        "target_shape": list(expected.shape), "elements": expected.numel()})

    model.load_state_dict(restored, strict=True)
    for name, observed in model.state_dict().items():
        if not torch.equal(observed.cpu(), restored[name].cpu()):
            raise ValueError(f"MiT-B0 post-load value verification failed: {name}")

    parameters = dict(model.named_parameters())
    transferred = sum(parameters[name].numel() for name in mapping)
    total = sum(value.numel() for value in parameters.values())
    mapping_sha256 = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "source": dict(MIT_B0_PROVENANCE),
        "source_sha256": digest,
        "mapping_sha256": mapping_sha256,
        "input_adaptation": MIT_B0_INPUT_ADAPTATION,
        "values_verified": True,
        "mapping": entries,
        "mapping_counts": dict(Counter(entry["action"] for entry in entries)),
        "native_decoder": [{"name": name, "shape": list(value.shape), "parameter": name in parameters}
                           for name, value in sorted(native.items())],
        "discarded_classifier": [{"name": name, "shape": list(source[name].shape)} for name in sorted(discarded)],
        "missing_source_keys": [],
        "unexpected_source_keys": [],
        "unexpected_target_keys": [],
        "unresolved_incompatible_shapes": [],
        "transferred_parameters": transferred,
        "total_parameters": total,
        "transferred_percentage": 100 * transferred / total,
    }
