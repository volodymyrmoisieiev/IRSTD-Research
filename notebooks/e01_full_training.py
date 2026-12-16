"""Drive E01 Full epochs through the existing segmentation notebook kernels."""

import ast
import json
import math
import os
import platform
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import e01_full_protocol as protocol
import pilot_data
import training_state as training
from e01_full_checkpoints import Checkpoints


def epoch_plan(size, seed, epoch):
    order_seed = training.epoch_seed(seed, epoch)
    generator = torch.Generator().manual_seed(order_seed)
    indices = torch.randperm(size, generator=generator).tolist()
    flips = (np.random.default_rng(order_seed).random(size) < protocol.POLICY["preprocessing"]["flip_probability"]
             ).tolist()
    return {"indices": indices, "flips": flips, "sha256": protocol.fingerprint([indices, flips]),
            "version": 1, "seed": order_seed}


class PlannedSamples(Dataset):
    def __init__(self, size, sample, *, plan=None, consumed=0):
        self.size = size
        self.sample = sample
        self.plan = plan
        self.consumed = consumed

    def __len__(self):
        return self.size - self.consumed

    def __getitem__(self, index):
        position = self.consumed + index
        if self.plan is None:
            return self.sample(position, False)
        return self.sample(self.plan["indices"][position], self.plan["flips"][position])


def empty_cursor():
    return {"samples": 0, "microbatches": 0, "groups": 0, "pixels": 0, "updates": 0, "overflows": 0,
            "sums": {}, "class_totals": [0.0] * 4, "train_profile": {}}


def json_logger(run_id, attempt, clock=time.monotonic):
    started = clock()

    def emit(event, **values):
        print("FULL " + json.dumps({"event": event, "run_id": run_id, "attempt": attempt,
                                    "elapsed_s": round(clock() - started, 3), **values},
                                   separators=(",", ":"), allow_nan=False), flush=True)
    return emit


class PauseAtBoundary(Exception):
    pass


class FullRun:
    """Own the consumed cursor and publish complete training/finalization boundaries."""

    def __init__(self, model, optimizer, scheduler, scaler, device, config, kernels, data, store,
                 output, emit, *, interval=900, clock=time.monotonic, pause_request=None,
                 window_observer=None):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("The checkpoint interval must be finite and positive.")
        self.model, self.optimizer, self.scheduler, self.scaler = model, optimizer, scheduler, scaler
        self.device, self.config, self.kernels, self.data, self.store = device, config, kernels, data, store
        if device.type == "cuda" and config["amp"] and not scaler.is_enabled():
            raise ValueError("Full Training requires an enabled CUDA GradScaler.")
        self.output, self.emit, self.interval, self.clock = Path(output), emit, interval, clock
        self.pause_request = pause_request or (lambda: None)
        self.window_observer = window_observer
        self.state = None
        self.checkpoint_at = self.progress_at = clock()
        self.phase_started = clock()
        self.phase_start_samples = 0

    @property
    def cursor(self):
        return self.state["cursor"]

    def save(self, *, improved=False):
        if any(parameter.grad is not None for parameter in self.model.parameters()):
            raise RuntimeError("Only cleared optimizer boundaries can be checkpointed.")
        values = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                  "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                  "rng": training.rng_state(cuda=self.device.type == "cuda"), "learning_rates": self.learning_rates()}
        reference = self.store.save(self.state | values, improved=improved)
        self.checkpoint_at = self.clock()
        return reference

    def learning_rates(self):
        return [group["lr"] for group in self.optimizer.param_groups]

    def restore(self, saved):
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.scaler.load_state_dict(saved["scaler"])
        if self.device.type == "cuda" and len(saved["rng"]["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Saved CUDA RNG count differs from this runtime.")
        training.restore_rng(saved["rng"], same_cuda=True, cuda=self.device.type == "cuda", fallback_seed=None)
        self.state = {key: saved[key] for key in ("epoch", "completed_epoch", "phase", "plan", "cursor", "history",
                                                 "progress", "global_optimizer_step", "optimizer_attempts",
                                                 "overflow_total", "pause_reason", "reviews")}
        plan = self.state["plan"]
        if plan != epoch_plan(self.data["train_size"], self.config["seed"], self.state["epoch"]):
            raise ValueError("Recovered permutation or augmentation decisions differ from the frozen plan.")

    def start_epoch(self, epoch):
        self.state.update(epoch=epoch, phase="train", cursor=empty_cursor(), pause_reason=None,
                          plan=epoch_plan(self.data["train_size"], self.config["seed"], epoch))

    def loader(self, *, optimize):
        tag = "train" if optimize else "val"
        seed = training.epoch_seed(self.config["seed"], self.state["epoch"], int(not optimize))
        planned = PlannedSamples(self.data[f"{tag}_size"], self.data[f"{tag}_sample"],
                                 plan=self.state["plan"] if optimize else None,
                                 consumed=self.cursor["samples"] if optimize else 0)
        workers = self.config["workers"]
        return DataLoader(
            planned, batch_size=self.config["physical_batch_size"] if optimize else self.config["validation_batch_size"],
            num_workers=workers, pin_memory=self.config["pin_memory"],
            generator=torch.Generator().manual_seed(seed), collate_fn=self.kernels["collate_segmentation"],
            multiprocessing_context="fork" if workers else None, drop_last=False,
        )

    def before_window(self, window, *, class_totals, profile, base_profile):
        self.store.check_owner()
        reason = self.pause_request()
        if reason:
            # This window has been dispatched, but no gradients or cursor changes belong to it.
            self.persist_window(class_totals, profile, base_profile, reason)
            raise PauseAtBoundary(reason)
        plan = self.state["plan"]
        offset = self.cursor["samples"]
        frames = [frame for batch in window for frame in batch["metadata"]]
        for position, frame in enumerate(frames, offset):
            if (frame["image_id"] != self.data["train_ids"][plan["indices"][position]]
                    or frame["flipped"] != plan["flips"][position]):
                raise ValueError(f"Data order or augmentation mismatch at consumed position {position}.")

    def after_window(self, window, *, pixels, sums, class_totals, updated, profile, base_profile):
        """Commit a whole accumulation group including a skipped AMP update."""
        self.optimizer.zero_grad(set_to_none=True)
        self.state["optimizer_attempts"] += 1
        self.state["global_optimizer_step"] += updated
        self.state["overflow_total"] += not updated
        cursor = self.cursor
        cursor["samples"] += sum(len(batch["metadata"]) for batch in window)
        cursor["microbatches"] += len(window)
        cursor["groups"] += 1
        cursor["pixels"] += pixels
        cursor["sums"] = sums
        cursor["updates"] += updated
        cursor["overflows"] += not updated
        if not updated:
            self.emit("amp_overflow", epoch=self.state["epoch"], samples=cursor["samples"],
                      optimizer_step=self.state["global_optimizer_step"], attempts=self.state["optimizer_attempts"],
                      next_scale=self.scaler.get_scale())
        if self.window_observer is not None:
            self.window_observer(window, updated)
        if self.clock() - self.progress_at >= 30:
            losses = self.kernels["mean_segmentation_losses"](sums, cursor["pixels"], cursor["samples"])
            self.progress("train", cursor["samples"], self.data["train_size"], loss=losses["loss"])
        reason = self.pause_request()
        final = cursor["samples"] == self.data["train_size"]
        if final or reason or self.clock() - self.checkpoint_at >= self.interval:
            self.persist_window(class_totals, profile, base_profile, reason, final=final)
        if reason:
            raise PauseAtBoundary(reason)

    def persist_window(self, class_totals, profile, base_profile, reason, *, final=False):
        self.cursor["class_totals"] = class_totals.cpu().tolist()
        current = profile.result("train")
        for key, value in base_profile.items():
            if key.startswith("train_max_") or key.startswith("train_peak_"):
                current[key] = max(current.get(key, 0), value)
            elif key != "train_images_per_second":
                current[key] = current.get(key, 0) + value
        current["train_images"] = self.cursor["samples"]
        current["train_images_per_second"] = current["train_images"] / current["train_time_s"]
        self.cursor["train_profile"] = current
        self.state.update(phase="post_train" if final else "train", pause_reason=reason)
        self.save()

    def progress(self, phase, samples, total, *, loss=None, force=False):
        current = self.clock()
        if not force and current - self.progress_at < 30:
            return
        processed = samples - self.phase_start_samples
        elapsed = current - self.phase_started
        eta = (total - samples) * elapsed / processed if elapsed >= 10 and processed >= 10 else None
        memory = ({"peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}
                  if self.device.type == "cuda" else {})
        self.emit("progress", phase=phase, epoch=self.state["epoch"], samples=samples, total=total, eta_s=eta,
                  optimizer_step=self.state["global_optimizer_step"], attempts=self.state["optimizer_attempts"],
                  overflows=self.state["overflow_total"], lr=self.learning_rates(), loss=loss, **memory)
        self.progress_at = current

    def validation_progress(self, profile, sums, pixels):
        if reason := self.pause_request():
            raise PauseAtBoundary(reason)
        if self.clock() - self.progress_at >= 30:
            losses = self.kernels["mean_segmentation_losses"](sums, pixels, profile.images)
            self.progress("validation", profile.images, self.data["val_size"], loss=losses["loss"])

    summarize_sweep = staticmethod(protocol.summarize_sweep)

    def export(self, status, reason):
        self.store.check_owner()
        history, progress = self.state["history"], self.state["progress"]
        training.write_json(self.output / "history.json", history)
        if history:
            import pandas as pd
            flat = [{key: value for key, value in row.items()
                     if key not in {"points", "operating_points", "fixed", "sensitivity"}} for row in history]
            training.atomic_write(self.output / "history.csv", lambda path: pd.DataFrame(flat).to_csv(path, index=False))
        record = {"status": status, "reason": reason, "completed_epoch": self.state["completed_epoch"],
                  "epoch": self.state["epoch"], "phase": self.state["phase"], "samples": self.cursor["samples"],
                  "checkpoint": self.store.source, "best": self.store.refs.get("best.pt"), "progress": progress,
                  "global_optimizer_step": self.state["global_optimizer_step"],
                  "optimizer_attempts": self.state["optimizer_attempts"], "amp_overflows": self.state["overflow_total"],
                  "reviews": self.state["reviews"]}
        training.write_json(self.output / "full_status.json", record)
        if status != "Running":
            self.emit("run_status", **{key: record[key] for key in (
                "status", "reason", "phase", "epoch", "samples", "completed_epoch", "global_optimizer_step")})
        return record

    def fit(self, execution, *, new, finalize_only=False):
        saved = self.store.open(new=new, verify_state=self.restore)
        if saved is None:
            if finalize_only:
                raise ValueError("Finalization requires a verified committed epoch.")
            self.state = {"completed_epoch": 0, "history": [], "progress": protocol.initial_progress(),
                          "global_optimizer_step": 0, "optimizer_attempts": 0, "overflow_total": 0, "reviews": {}}
            self.start_epoch(1)
            self.save()
        del saved
        if any(review > self.state["completed_epoch"] for review in (
            execution.get("initial_reviewed", []) + execution.get("no_feasible_reviewed", [])
        )):
            raise PermissionError("A review must refer to a completed epoch in the restored lineage.")
        execution = dict(execution)
        for key in ("initial_reviewed", "no_feasible_reviewed"):
            if reviews := execution.get(key, []):
                self.state["reviews"][key] = {"epoch": reviews[0], "approval": execution.get("approval")}
            elif key in self.state["reviews"]:
                execution[key] = [self.state["reviews"][key]["epoch"]]
        self.emit("authorization", approval=execution.get("approval"), mode=execution.get("mode"),
                  initial_reviewed=execution.get("initial_reviewed", []),
                  no_feasible_reviewed=execution.get("no_feasible_reviewed", []),
                  pause_after_epoch=execution.get("pause_after_epoch"))
        while True:
            completed, phase = self.state["completed_epoch"], self.state["phase"]
            status, reason = protocol.boundary_status(self.config, execution, completed, self.state["progress"])
            if status != "Running":
                return self.export(status, reason)
            if finalize_only:
                return self.export("Paused", "finalized_committed_history")
            if self.state["pause_reason"] and execution.get("mode") != "continue":
                return self.export("Paused", self.state["pause_reason"])
            if phase == "epoch_complete":
                self.start_epoch(completed + 1)
            try:
                if self.state["phase"] == "train":
                    self.phase_started, self.phase_start_samples = self.clock(), self.cursor["samples"]
                    self.progress("train", self.cursor["samples"], self.data["train_size"], force=True)
                    self.kernels["train_epoch"](self.model, self.loader(optimize=True), self.optimizer,
                                                self.scaler, self.device, self.config, full=self)
                if reason := self.pause_request():
                    raise PauseAtBoundary(reason)
                self.finalize_epoch()
            except PauseAtBoundary as pause:
                return self.export("Paused", str(pause))

    def finalize_epoch(self):
        if self.state["phase"] != "post_train":
            raise RuntimeError("Validation requires a committed post-training state.")
        self.store.check_owner()
        epoch = self.state["epoch"]
        self.phase_started, self.phase_start_samples = self.clock(), 0
        self.progress("validation", 0, self.data["val_size"], force=True)
        val_losses, sweep, val_profile = self.kernels["validate_epoch"](
            self.model, self.loader(optimize=False), self.device, self.config, full=self)
        if val_profile["val_images"] != self.data["val_size"]:
            raise ValueError("Full Epoch Selection coverage differs from the role manifest.")
        self.emit("validation_complete", epoch=epoch, samples=val_profile["val_images"], loss=val_losses["loss"])
        if reason := self.pause_request():
            raise PauseAtBoundary(reason)
        lr = self.learning_rates()[0]
        progress = self.state["progress"]
        point = sweep["operating_points"]["1.00"]["point"]
        improved = protocol.observe_epoch(progress, self.scheduler, epoch, point)
        train_losses = self.kernels["mean_segmentation_losses"](
            self.cursor["sums"], self.cursor["pixels"], self.cursor["samples"])
        train_losses.update(training.summarize_class_bce(np.asarray(self.cursor["class_totals"])))
        row = {
            "epoch": epoch, "evaluation_label": "Full Epoch Selection",
            "learning_rate": lr, "next_learning_rate": self.learning_rates()[0],
            **{f"train_{key}": value for key, value in train_losses.items()},
            **{f"val_{key}": value for key, value in val_losses.items()},
            **self.cursor["train_profile"], **val_profile, **sweep,
            **{f"val_{key}": point[key] if point else None
               for key in ("object_f1", "fppi", "pd", "threshold", "pixel_f1")},
            "val_fixed_object_f1": sweep["fixed"]["object_f1"], "val_fixed_threshold": sweep["fixed"]["threshold"],
            "best_checkpoint": improved, "feasible": point is not None,
            "missing_reason": sweep["operating_points"]["1.00"]["reason"],
            "without_improvement": progress["without_improvement"], "early_stopped": progress["early_stopped"],
            "train_plan_sha256": self.state["plan"]["sha256"], "amp_overflows": self.cursor["overflows"],
            "optimizer_attempts": self.state["optimizer_attempts"],
            "global_optimizer_step": self.state["global_optimizer_step"],
        }
        self.state.update(phase="epoch_complete", completed_epoch=epoch, pause_reason=None)
        self.state["history"].append(row)
        self.save(improved=improved)
        self.export("Running", None)
        self.emit("epoch_committed", **{key: row[key] for key in (
            "epoch", "train_loss", "val_loss", "val_object_f1", "val_fppi", "val_pd", "val_threshold", "val_pixel_f1",
            "learning_rate", "next_learning_rate", "without_improvement", "feasible", "missing_reason",
            "amp_overflows", "global_optimizer_step", "optimizer_attempts")})


ARCHITECTURES = {
    "unet": ("UNet", "prepare_unet_sample", {"DoubleConv"}),
    "dnanet": ("DNANet", "prepare_irstd_sample",
               {"ResidualAttentionBlock", "residual_stage", "ChannelAttention", "SpatialAttention",
                "supervised_segmentation_loss", "final_logits"}),
    "segformer": ("SegFormerB0", "prepare_segformer_sample",
                  {"feature_to_tokens", "tokens_to_feature", "OverlapPatchEmbedding", "SpatialReductionAttention",
                   "MixFFN", "DropPath", "MixTransformerBlock", "initialize_mit", "MixTransformerStage",
                   "MixTransformerB0", "SegFormerMLPDecoder"}),
}


def notebook_selection(notebook, slug):
    """Select the executable definitions shared by Full and its Colab package."""
    model, sample, architecture = ARCHITECTURES[slug]
    names = architecture | {model, sample, "collate_segmentation", "create_optimizer", "segmentation_loss",
                            "segmentation_training_terms", "update_segmentation_totals", "mean_segmentation_losses",
                            "apply_accumulated_gradients", "train_epoch", "validate_epoch", "component_objects",
                            "match_objects", "as_numpy", "SegmentationMetrics", "safe_ratio", "metric_results"}
    constants = {"MODEL_CONFIG", "PAD_MULTIPLE", "FLIP_PROBABILITY", "DICE_EPSILON", "PROBABILITY_THRESHOLD",
                 "PRIMARY_TOLERANCE", "LOCALIZATION_TOLERANCES", "FROC_THRESHOLDS"}
    if slug == "segformer":
        constants |= {"STAGES", "MLP_RATIO"}
    if slug == "dnanet":
        constants.add("SUPERVISION_WEIGHTS")
    paths = {notebook: (names, constants),
             notebook.with_name("02_Preprocessing.ipynb"): (
                 {"load_grayscale", "binarize_mask", "normalize_intensity", "maybe_flip", "pad_window", "padded_shape"}, set())}
    for path, (functions, assignments) in paths.items():
        contents = json.loads(path.read_text(encoding="utf-8"))
        sources = ["".join(cell["source"]) for cell in contents["cells"] if cell["cell_type"] == "code"]
        nodes = []
        for index, source in enumerate(sources):
            statements = ast.parse(source, filename=str(path)).body
            if path == notebook and index == 0:
                nodes.extend(statement for statement in statements if isinstance(statement, (ast.Import, ast.ImportFrom))
                             or isinstance(statement, ast.Try))
            for statement in statements:
                candidates = statement.body if isinstance(statement, ast.If) else [statement]
                for node in candidates:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in functions:
                        nodes.append(node)
                    elif (isinstance(node, ast.Assign) and len(node.targets) == 1
                          and getattr(node.targets[0], "id", None) in assignments):
                        nodes.append(node)
        yield path, ast.Module(body=nodes, type_ignores=[]), functions | assignments


def notebook_kernels(notebook, slug):
    """Load definitions and named constants only. No diagnostic or reporting cells run."""
    namespace = {"__name__": __name__, "full_protocol": protocol}
    code_hashes = {}
    for path, tree, required in notebook_selection(notebook, slug):
        exec(compile(tree, str(path), "exec"), namespace)
        if missing := required - namespace.keys():
            raise ValueError(f"Missing notebook definitions in {path.name}: {sorted(missing)}")
        code_hashes[path.name] = protocol.fingerprint(ast.dump(tree))
    model, sample, _ = ARCHITECTURES[slug]
    return namespace, model, sample, code_hashes


def runtime_fingerprint(runtime, device):
    details = training.runtime_details({}, device, runtime["environment"].lower())
    for key in ("free_vram_bytes", "total_vram_bytes", "nvidia_gpus"):
        details.pop(key, None)
    return details | {"cuda_build": torch.version.cuda, "driver": training.cuda_driver_version(),
                      "float32_matmul_precision": torch.get_float32_matmul_precision(),
                      "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                      "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                      "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG")}


def segmentation_data(cache, roles, kernels, sample_name, *, verify_layout=True):
    cache = protocol.verify_cache(cache, roles) if verify_layout else Path(cache).resolve(strict=True)

    def load_allowed(record):
        image, mask = (kernels["load_grayscale"](protocol.cache_path(cache, vars(record), key))
                       for key in ("image_path", "mask_path"))
        shape = (int(record.image_height), int(record.image_width))
        if (image.shape != shape or mask.shape != shape or image.dtype != np.uint8
                or pilot_data.pixel_digest(image) != record.pixel_sha256
                or int(np.count_nonzero(mask)) != int(record.mask_foreground_pixels)):
            raise ValueError(f"Allowlisted cache contents differ for image {record.image_id}.")
        return image, mask

    kernels["load_final_frame"] = load_allowed

    def sample_role(role, label):
        records = protocol.authorized_records(roles, role)

        def sample(index, flip):
            result = kernels[sample_name](SimpleNamespace(**records[index]), label, augment=(label == "Train"),
                                          rng=SimpleNamespace(random=lambda: 0.0 if flip else 1.0))
            for key in ("image", "target", "valid_mask"):
                result[key] = torch.from_numpy(result[key])
            return result
        return sample

    return {"train_size": len(roles["full_train"]), "val_size": len(roles["full_epoch_selection"]),
            "train_ids": [row["image_id"] for row in roles["full_train"]],
            "train_sample": sample_role("full_train", "Train"),
            "val_sample": sample_role("full_epoch_selection", "Validation")}


def run_worker(row, paths, runtime, notebook, slug, attempt, *, managed=None):
    execution = protocol.authorize(row)
    if row["environment"] == "Colab" and managed is None:
        raise RuntimeError("Full Colab needs the validated durable backend and ownership integration.")
    config = protocol.effective_config(row, slug)
    if config["workers"] and platform.system() != "Linux":
        raise ValueError("Exact Full resume with workers > 0 is supported on Linux fork only.")
    if not paths.get("full_dataset_root"):
        raise PermissionError("Set IRSTD_FULL_DATASET_ROOT to the isolated, allowlisted cache.")
    project = Path(paths["project_root"])
    overlay = project / "data/processed/irdst_joint_confirmation_roles_s20261129_v1.csv"
    roles, manifest = protocol.read_roles(paths["manifest"], overlay)
    kernels, model_name, sample_name, code = notebook_kernels(notebook, slug)
    config["architecture"] = kernels["MODEL_CONFIG"]
    if slug == "dnanet" and list(kernels["SUPERVISION_WEIGHTS"]) != config["loss"]["dnanet_supervision"]:
        raise ValueError("The notebook supervision weights differ from the frozen protocol.")
    if slug == "segformer":
        config["encoder_stages"] = kernels["STAGES"]
        config["mlp_ratio"] = kernels["MLP_RATIO"]
    for name, expected in (("PAD_MULTIPLE", config["preprocessing"]["pad_multiple"]),
                           ("FLIP_PROBABILITY", config["preprocessing"]["flip_probability"]),
                           ("DICE_EPSILON", config["loss"]["dice_epsilon"])):
        if kernels[name] != expected:
            raise ValueError(f"Notebook {name} differs from the frozen protocol.")
    for name in ("e01_full_training.py", "e01_full_checkpoints.py", "e01_full_protocol.py",
                 "e01_full_policy.json", "training_state.py", "pilot_data.py"):
        code[name] = training.manifest_digest(notebook.with_name(name))
    training.validate_cuda(config["amp"])
    device = torch.device("cuda", torch.cuda.current_device())
    data = segmentation_data(paths["full_dataset_root"], roles, kernels, sample_name)
    numerical = runtime_fingerprint({"environment": "Managed"} if managed else runtime, device) | {
        "numpy": np.__version__, "opencv": kernels["cv2"].__version__,
        "pillow": kernels["Image"].__version__, "torch_config": torch.__config__.show(),
    }
    identity = {"config": config, "code": code, "manifest": manifest, "runtime": numerical,
                "train_size": data["train_size"]}
    scope = Path(slug, "full", row["experiment"], row["run_id"])
    output = Path(paths["output_root"]) / scope
    checkpoints = Path(paths["checkpoint_root"]) / scope
    emit = managed.emit if managed else json_logger(row["run_id"], attempt)
    with ExitStack() as stack:
        stack.enter_context(training.run_lock(checkpoints))
        stack.enter_context(training.run_lock(output))
        if execution["mode"] == "initial" and any(path.name != ".writer.lock" for path in output.iterdir()):
            raise FileExistsError(f"Use a new Full output directory: {output}")
        training.seed_randomness(config["seed"], cuda=True)
        model = kernels[model_name](**config["architecture"]).to(device)
        if sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) != (
            protocol.POLICY["models"][slug]["parameters"]
        ):
            raise ValueError("The notebook model does not have the frozen number of trainable parameters.")
        identity["initial_model_sha256"] = training.initial_model_digest(model)
        optimizer, scheduler, scaler = kernels["create_optimizer"](model, config)
        store = (stack.enter_context(managed.checkpoints(checkpoints, identity, execution))
                 if managed else Checkpoints(checkpoints, identity, emit))

        def pause_request():
            if managed and (reason := managed.pause_request()):
                return reason
            path = output / "pause.request.json"
            if not path.is_file():
                return None
            reason = json.loads(path.read_text(encoding="utf-8"))["reason"]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("A pause request needs a nonempty reason.")
            return reason

        run = FullRun(model, optimizer, scheduler, scaler, device, config, kernels, data, store, output, emit,
                      interval=execution.get("checkpoint_interval_seconds", protocol.POLICY["checkpoint_interval_seconds"]),
                      pause_request=pause_request)
        result = run.fit(execution, new=execution["mode"] == "initial",
                         finalize_only=execution.get("finalize_only", False))
        if managed:
            managed.finish(result, output)
        best_point = result["progress"]["best_point"]
        return result | {"last_epoch": result["completed_epoch"], "last_checkpoint": store.refs.get("last.pt"),
                         "best_checkpoint": result["best"], "best_val_f1": best_point["object_f1"] if best_point else None}
