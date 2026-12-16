import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT / "outputs" / "demo"
RELEASE_ID = "38d31b8e77ae0b05e711e7e083ec89ea9a5b8b7aeb391e3514f7ff68c74a0125"
RELEASE = PROJECT / "results" / "final_test"
ASSETS = PROJECT / "outputs/final_test_preparation/colab/27_All_Models_Final_Test_Assets.zip"
DEFAULT_MODEL = "segformer_imagenet"
DEFAULT_VIEWS = ("Original", "Detection")
VIEWS = (*DEFAULT_VIEWS, "Binary Mask", "Probability Map", "Grad-CAM")
TRAINING = {"unet": "Scratch", "dnanet": "Scratch", "segformer_imagenet": "ImageNet fine-tuning",
            "yolo_scratch": "Scratch", "yolo_coco": "COCO fine-tuning"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Architecture:
    grad_layer: str
    grad_target: str
    postprocessing: str
    loading: str = "Strict FP32 state dict"

    @property
    def views(self):
        return VIEWS if self.grad_target == "foreground" else (*DEFAULT_VIEWS, "Grad-CAM")


ARCHITECTURES = {
    "unet": Architecture("decoders.3", "foreground", "Sigmoid and SAUF components"),
    "dnanet": Architecture("fusion", "foreground", "Fused logits, sigmoid and SAUF components"),
    "segformer": Architecture("decoder.fusion", "foreground", "Native logits, sigmoid and SAUF components",
                              "Strict FP32 state dict with frozen BN8"),
    "yolo": Architecture("one2one_cv3", "one-to-one class logit",
                         "One-to-one decode, canonical P2 box filtering and stable rank"),
}


@dataclass(frozen=True)
class Checkpoint:
    record: dict
    threshold: float
    preprocessing: str

    @property
    def path(self):
        return PROJECT / self.record["source"]

    @property
    def architecture(self):
        return ARCHITECTURES[self.record["architecture"]]

    @property
    def training(self):
        return TRAINING[self.record["model"]]


class ModelRegistry:
    def __init__(self):
        self.configuration = read_json(RELEASE / "frozen_configuration.json")
        thresholds = read_json(RELEASE / "frozen_operating_points.json")
        receipt = read_json(RELEASE / "test_release_request.json")
        provenance = read_json(RELEASE / "checkpoint_provenance.json")
        if (fingerprint(self.configuration) != RELEASE_ID or receipt["configuration_sha256"] != RELEASE_ID
                or fingerprint(thresholds) != receipt["frozen_thresholds_sha256"]
                or provenance != self.configuration["checkpoints"]):
            raise ValueError("Frozen release metadata failed verification.")

        self.checkpoints = {
            row["id"]: Checkpoint(row, thresholds[row["id"]]["thresholds"]["1.00"]["threshold"],
                                  self.configuration["preprocessing"])
            for row in provenance
        }
        self.models = {}
        self.aliases = {}
        for checkpoint in self.checkpoints.values():
            row = checkpoint.record
            self.models[row["model"]] = row["title"]
            for alias in row["aliases"]:
                self.aliases[row["model"], alias] = checkpoint

    def select(self, model, alias):
        return self.aliases[model, alias.lower()]


def verify_release_support():
    """Check portable demo inputs previously compared with the frozen private bundle."""
    data = (PROJECT / "demo/support.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != "31c6b54922c6e674c3dd3eb871018d3798f48068a73e2810576473b4ee3565fb":
        raise ValueError("Unexpected demo support manifest")
    for name, digest in json.loads(data).items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen support file differs for {name}")
