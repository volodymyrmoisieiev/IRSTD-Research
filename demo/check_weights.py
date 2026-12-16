"""Offline CPU smoke test of the public demo, without datasets or UI startup."""
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                  HF_HUB_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False")


def main():
    import numpy as np
    from .registry import ModelRegistry
    from .inference import ImageInference

    registry = ModelRegistry()
    engine = ImageInference(registry, device="cpu")
    image = np.random.default_rng(2026).integers(0, 256, (97, 129), dtype=np.uint8)
    for key, checkpoint in registry.checkpoints.items():
        for alias in checkpoint.record["aliases"]:
            if registry.select(checkpoint.record["model"], alias) is not checkpoint:
                raise ValueError(f"Alias mismatch for {key}")
        result = engine.predict(image, checkpoint)
        if result.checkpoint_id != key or not np.isfinite(result.boxes).all():
            raise ValueError(f"Invalid prediction for {key}")
        if checkpoint.record["architecture"] == "yolo":
            if result.scores is None or not np.isfinite(result.scores).all():
                raise ValueError(f"Invalid scores for {key}")
        elif result.mask.shape != image.shape or not np.isfinite(result.probabilities).all():
            raise ValueError(f"Invalid mask for {key}")
        print(key, "passed", flush=True)


if __name__ == "__main__":
    main()
