"""SegFormer Full epoch selection with a checkpointed evaluation overlay."""

from e01_full_training import FullRun, PauseAtBoundary
import e01_full_protocol as protocol
import training_state as training
from segformer_bn import METHOD, evaluation_record, recalibrated_copy


class SegFormerFullRun(FullRun):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.validate_epoch = self.kernels["validate_epoch"]
        self.kernels = self.kernels | {"validate_epoch": self.validate_recalibrated}

    def start_epoch(self, epoch):
        super().start_epoch(epoch)
        self.state.pop("segformer_evaluation", None)

    def restore(self, saved):
        super().restore(saved)
        if "segformer_evaluation" in saved:
            self.state["segformer_evaluation"] = saved["segformer_evaluation"]

    def summarize_sweep(self, metrics, results):
        self.validation_rows = [
            {"threshold": threshold, "tolerance_px": tolerance, "images": metrics.images,
             "valid_pixels": metrics.valid_pixels, **row["pixel"], **objects,
             **{key: int(metrics.objects[threshold][tolerance][key]) for key in ("tp", "fp", "fn")},
             **{f"pixel_{key}": int(value)
                for key, value in zip(("tp", "fp", "fn"), metrics.pixel[threshold])}}
            for threshold, row in results.items() for tolerance, objects in row["object"].items()
        ]
        return super().summarize_sweep(metrics, results)

    def validate_recalibrated(self, model, loader, device, config, *, full):
        def check_boundary():
            if reason := self.pause_request():
                raise PauseAtBoundary(reason)

        with recalibrated_copy(model, self.data, device, check_boundary) as (isolated, buffers, count):
            losses, sweep, profile = self.validate_epoch(isolated, loader, device, config, full=full)
        source = {key: self.store.source[key] for key in ("id", "sequence", "sha256")}
        source["owner"] = self.store.owner["uuid"]
        self.state["segformer_evaluation"] = (
            evaluation_record(buffers, self.state["epoch"], count, source)
            | {"sweep_all_tolerances": self.validation_rows})
        return losses, sweep, profile

    def save(self, *, improved=False):
        if self.state["phase"] == "epoch_complete":
            row = self.state["history"][-1]
            row.update(evaluation_method=METHOD,
                       evaluation_buffers_sha256=self.state["segformer_evaluation"]["buffers_sha256"])
        return super().save(improved=improved)

    def export(self, status, reason):
        record = super().export(status, reason)
        history = self.state["history"]
        best = record["best"]
        if best:
            index = record["progress"]["best_point"]["epoch"] - 1
            record["best_evaluation"] = {
                "training_checkpoint": best, "epoch": index + 1, "method": METHOD,
                "buffers_sha256": history[index]["evaluation_buffers_sha256"],
                "state_loader": "segformer_bn.evaluation_state",
            }
            training.write_json(self.output / "best_evaluation.json", record["best_evaluation"])
        if self.state["phase"] == "epoch_complete":
            row = history[-1]
            epoch = row["epoch"]
            evaluation = self.state["segformer_evaluation"]
            training.write_json(self.output / f"evaluation-epoch-{epoch:02d}.json", {
                "training_checkpoint": self.store.source, "evaluation_state": evaluation,
                "frames": row["val_images"],
                "losses": {key[4:]: value for key, value in row.items()
                           if key in {"val_loss", "val_dice_loss", "val_bce_loss",
                                      "val_unweighted_foreground_bce", "val_unweighted_background_bce",
                                      "val_foreground_pixels", "val_background_pixels"}},
                **{key: row[key] for key in ("points", "operating_points", "fixed", "sensitivity")},
            })
        training.write_json(self.output / "full_status.json", record)
        return record
