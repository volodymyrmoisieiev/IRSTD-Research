"""Selective FP32 recovery overlay for the frozen E01 DNANet release."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import traceback
from types import MethodType
from uuid import uuid4

import torch

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_protocol as protocol
import e01_full_training as full
import training_state as training


BRANCH = "g12-fusion-conv1-bn1-fp32-v1"
TRAIN_PRECISION_SCOPE = ["fusion.0.conv1", "fusion.0.bn1"]
STRESS_PROTOCOL = "g12-fusion-range-stress-v1"
WRITER = "e01_dnanet_g12_fp32_v1_writer"
HEAD = "e01_dnanet_g12_fp32_v1_head"
POSITION, FRAME, BASELINE_STEP = 7866, "00018187", 8726
TARGET_WINDOW_START, TARGET_WINDOW_END = 7864, 7868
START, STOP, START_STEP = 7052, 8256, 8523
WINDOWS = (STOP - START) // 4
CAP = 3
FULL_CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fusion_forward(block, inputs):
    # Keep the wide convolution result in FP32 through its normalization.
    with torch.autocast(inputs.device.type, enabled=False):
        normalized = block.bn1(block.conv1(inputs.float()))
    features = block.relu(normalized)
    features = block.bn2(block.conv2(features))
    features = features * block.channel_attention(features)
    features = features * block.spatial_attention(features)
    return block.relu(features + block.shortcut(inputs))


def install(model):
    block = model.fusion[0]
    require(isinstance(block.conv1, torch.nn.Conv2d) and isinstance(block.bn1, torch.nn.BatchNorm2d),
            "The pinned DNANet fusion block differs from the validated structure.")
    require(all(p.dtype == torch.float32 for module in (block.conv1, block.bn1) for p in module.parameters()),
            "Selective FP32 requires the original FP32 model parameters.")
    native_forward = block.forward

    def forward(this, inputs):
        if not this.training or not torch.is_autocast_enabled(inputs.device.type):
            return native_forward(inputs)
        return fusion_forward(this, inputs)

    block.forward = MethodType(forward, block)
    return model


def stress_fusion(saved, device, kernels, model_name):
    config = saved["identity"]["config"]
    model = kernels[model_name](**config["architecture"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.train()
    block = model.fusion[0]
    weight = block.conv1.weight.detach()
    l1 = weight.abs().flatten(1).sum(1)
    channel = int(l1.argmax())
    # Place one signed receptive field inside the magnitude bounds of the recorded failure.
    amplitude = min(1300.0, 80_000.0 / float(l1[channel]))
    features = torch.zeros((1, weight.shape[1], 32, 32), dtype=torch.float16, device=device)
    features[0, :, 15:18, 15:18] = amplitude * weight[channel].sign()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16):
        baseline = block.conv1(features)
    baseline_nonfinite = int((~torch.isfinite(baseline)).sum())
    require(torch.isfinite(features).all().item() and baseline.dtype == torch.float16
            and torch.isinf(baseline[0, channel, 16, 16]).item() and baseline_nonfinite > 0,
            "The focused convolution stress control did not demonstrate FP16 overflow.")
    del baseline

    install(model)
    activations = {}

    def check_scope(name):
        def observe(_, args, output):
            activations[name] = {"input_dtype": str(args[0].dtype), "dtype": str(output.dtype),
                                 "nonfinite": int((~torch.isfinite(output)).sum())}
        return observe

    block.conv1.register_forward_hook(check_scope(TRAIN_PRECISION_SCOPE[0]))
    block.bn1.register_forward_hook(check_scope(TRAIN_PRECISION_SCOPE[1]))
    optimizer, _, scaler = kernels["create_optimizer"](model, config, device_type=device.type)
    features.requires_grad_()
    with torch.autocast(device.type, dtype=torch.float16):
        fused = model.fusion(features)
        logits = model.final_head(fused)
    target = torch.zeros_like(logits, dtype=torch.float32)
    target[0, 0, 16, 16] = 1
    terms = kernels["segmentation_loss"](logits, target, torch.ones_like(target, dtype=torch.bool),
                                         pos_weight=config["pos_weight"])
    require(set(activations) == set(TRAIN_PRECISION_SCOPE)
            and all(item == {"input_dtype": "torch.float32", "dtype": "torch.float32", "nonfinite": 0}
                    for item in activations.values())
            and torch.stack([torch.isfinite(t).all() for t in (fused, logits, *terms.values())]).all().item(),
            "The selective fusion stress pass produced nonfinite activations or loss.")
    scaler.scale(terms["total"]).backward()
    require(features.grad is not None and torch.isfinite(features.grad).all().item(),
            "The selective fusion stress input gradient is nonfinite.")
    updated = kernels["apply_accumulated_gradients"](model, optimizer, scaler)
    require(updated is True and optimizer.state
            and all(torch.isfinite(t).all().item() for t in model.state_dict().values())
            and all(torch.isfinite(t).all().item() for item in optimizer.state.values() for t in item.values()),
            "The selective fusion stress did not finish with a finite AdamW update.")
    return {"protocol": STRESS_PROTOCOL, "device": device.type, "input_abs_max": float(features.detach().abs().max()),
            "output_channel": channel, "fp16_nonfinite": baseline_nonfinite, "selective": activations,
            "finite_loss": True, "finite_gradients": True, "finite_optimizer_state": True, "successful_updates": 1}


class Validation:
    window_end = TARGET_WINDOW_END

    def __init__(self, emit):
        self.emit = emit
        self.target = False
        self.frame = None
        self.window_verified = False
        self.activations = {}
        self.finite = {}
        self.steps = []
        self.stress_result = None

    def stress(self, saved, device, kernels, model_name):
        self.stress_result = stress_fusion(saved, device, kernels, model_name)
        self.emit("selective_fp32_fusion_stress_pass", **self.stress_result)

    def attach(self, model):
        install(model)
        block = model.fusion[0]

        def inspect(name):
            def record(_, inputs, output):
                self.finite[name] = torch.isfinite(output.detach()).all()
                if name in TRAIN_PRECISION_SCOPE:
                    require(inputs[0].dtype == output.dtype == torch.float32,
                            f"The validated FP32 activation boundary changed at {name}.")
                if self.target:
                    if name in TRAIN_PRECISION_SCOPE:
                        self.activations[name] = {"input_dtype": str(inputs[0].dtype), "dtype": str(output.dtype),
                                                  "nonfinite": int((~torch.isfinite(output)).sum())}
            return record

        block.conv1.register_forward_hook(inspect(TRAIN_PRECISION_SCOPE[0]))
        block.bn1.register_forward_hook(inspect(TRAIN_PRECISION_SCOPE[1]))
        block.register_forward_hook(inspect("fusion.0"))

    def before_sample(self, position, batch, step):
        self.finite.clear()
        self.target = position == POSITION
        if self.target:
            require(batch["metadata"][0]["image_id"] == FRAME and step == BASELINE_STEP,
                    "Replay did not reach the traced frame at its expected pre-update state.")

    def after_sample(self, outputs, terms, report):
        require(len(outputs) == 4, "Selective replay must retain all four heads.")
        require(set(self.finite) == {*TRAIN_PRECISION_SCOPE, "fusion.0"}
                and torch.stack([*self.finite.values(), *(torch.isfinite(t).all() for t in (*outputs, *terms.values()))])
                .all().item(), "Selective replay produced nonfinite fusion activations, logits or loss.")
        if self.target:
            require(set(self.activations) == set(TRAIN_PRECISION_SCOPE)
                    and all(item == {"input_dtype": "torch.float32", "dtype": "torch.float32", "nonfinite": 0}
                            for item in self.activations.values()), "The traced fusion block failed its FP32 checks.")
            self.frame = {"image_id": FRAME, "zero_based": POSITION, "optimizer_step_before": BASELINE_STEP,
                          "activations": self.activations, "heads": report()}
            self.emit("selective_fp32_target_finite", **self.frame)
            self.target = False

    def after_window(self, run, updated):
        require(updated is True, "Selective FP32 replay observed nonfinite accumulated gradients or a skipped update.")
        self.steps.append(run.state["global_optimizer_step"])
        if run.cursor["samples"] == self.window_end:
            self.window_verified = (self.frame is not None and run.state["global_optimizer_step"] == BASELINE_STEP + 1)
            require(self.window_verified, "The formerly failing accumulation window did not update AdamW.")
            self.emit("selective_fp32_target_window_updated", samples=self.window_end, optimizer_step=BASELINE_STEP + 1)

    def finish(self, run):
        require(self.stress_result and self.window_verified
                and self.steps == list(range(START_STEP + 1, START_STEP + WINDOWS + 1))
                and run.cursor["samples"] == STOP and run.state["overflow_total"] == 0,
                "Selective FP32 did not complete the entire bounded replay with finite updates.")
        return {"start_cursor": START, "stop_cursor": STOP, "successful_updates": len(self.steps),
                "final_optimizer_step": self.steps[-1], "amp_overflows": 0, "target": self.frame,
                "fusion_stress": self.stress_result}


def lineage(source_store, worker_sha):
    return {"branch": BRANCH, "source": source_store.source, "inherited_best": source_store.refs["best.pt"],
            "parent_identity_sha256": source_store.identity_digest, "overlay_sha256": training.manifest_digest(__file__),
            "diagnostic_worker_sha256": worker_sha, "precision_scope": TRAIN_PRECISION_SCOPE,
            "transition": {"epoch": 2, "cursor": START, "optimizer_step": START_STEP},
            "parent_evidence": {"frame": FRAME, "sample": POSITION + 1, "optimizer_step": BASELINE_STEP,
                                "operator": "aten.convolution.default", "module": TRAIN_PRECISION_SCOPE[0],
                                "nonfinite_activations": 1308},
            "validation_protocol": STRESS_PROTOCOL, "validation_amp": False}


def receipt_path(root, run_id):
    return root / "recovery_evidence" / run_id / BRANCH / "validation" / f"{launch.runtime_id()}.json"


def record_validation(root, run_id, lineage_record, result, check_released):
    require(result is not None, "Selective FP32 validation ended before replay acceptance.")
    head = check_released()
    path = receipt_path(root, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"lineage": lineage_record, "source_head": head, "runtime_id": launch.runtime_id(),
              "verified_utc": datetime.now(timezone.utc).isoformat(), "result": result}
    manual.publish_record(path, record)
    return path


class RecoveryWriter(production.DriveWriter):
    """Fence the isolated branch on the canonical notebook, while checking the frozen source."""

    def __init__(self, http, file_id, source_head, source_attempt):
        super().__init__(http, file_id)
        self.source_head, self.source_attempt = source_head, source_attempt

    def read(self):
        etag, properties, values = super().read()
        require(values.get(production.WRITER_KEY) == f"{self.source_attempt}:released"
                and values.get(production.HEAD_KEY) == self.source_head,
                "The original DNANet writer or G12 watermark changed.")
        return etag, properties, values | {
            production.WRITER_KEY: values.get(WRITER),
            production.HEAD_KEY: values.get(HEAD),
        }

    def update(self, etag, properties, changes, *, operation):
        keys = {production.WRITER_KEY: WRITER, production.HEAD_KEY: HEAD}
        return super().update(etag, properties, {keys[key]: value for key, value in changes.items()},
                              operation=operation)

    def release_branch(self):
        # A source change must block training writes, while a matching branch owner can still release.
        etag, properties, values = super().read()
        require(self.owner is not None and values.get(WRITER) == self.owner,
                "Branch writer ownership changed before release.")
        self.update(etag, properties, {production.WRITER_KEY: self.owner.replace(":held", ":released")},
                    operation="release_writer")
        self.owner = None


class RecoveryCheckpoints(production.ProductionCheckpoints):
    def __init__(self, local, branch, identity, emit, writer, settings, execution, source_store, record):
        require(protocol.fingerprint(identity) == source_store.identity_digest,
                "Production identity differs from the verified original run.")
        self.source_store = source_store
        self.recovery = record
        self.inherited = {source_store.source["id"]: source_store.source,
                          source_store.refs["best.pt"]["id"]: source_store.refs["best.pt"]}
        super().__init__(local, branch / "manual/checkpoints", branch / "epoch_archive",
                         identity | {"dnanet_recovery": record}, emit, writer, settings, "a100-40gb", execution)

    def load(self, reference, path=None):
        if path is None and reference["id"] in self.inherited:
            require(reference == self.inherited[reference["id"]], "Inherited source reference changed.")
            return self.source_store.load(reference)
        return super().load(reference, path)

    def archive_receipt(self, reference, epoch):
        if reference["id"] in self.inherited:
            require(epoch == 1 and reference == self.source_store.refs["best.pt"],
                    "Inherited E1 reference changed.")
            return
        return super().archive_receipt(reference, epoch)

    def open(self, *, new, verify_state=None):
        require(not new, "The recovery branch requires the verified G12 lineage.")
        self.writer.check(force=True)
        directory = self.backend.directory
        owner_path = directory / "full_run.json"
        if owner_path.is_file():
            return super().open(new=False, verify_state=verify_state)
        require(self.writer.head is None and not directory.exists(),
                "The branch has partial state. Review its journal before proceeding.")
        self.backend.archive.mkdir(exist_ok=False)
        self.backend.initialize()
        self.owner = {"uuid": self.source_store.owner["uuid"], "identity": self.identity,
                      "identity_sha256": self.identity_digest}
        manual.publish_record(owner_path, self.owner)
        manual.publish_record(self.backend.archive / "legacy-generations.json", {"generations": []})
        self.source = self.source_store.source
        self.sequence = self.source["sequence"]
        self.refs = {key: self.source_store.refs[key] for key in ("best.pt", "last.pt", "latest_step.pt")}
        saved = self.source_store.load(self.source)
        if verify_state is not None:
            verify_state(saved)
        self.save(saved)
        return saved


class RecoveryAttempt(production.ProductionAttempt):
    def __init__(self, *args, source_store, lineage_record):
        super().__init__(*args)
        self.source_store = source_store
        self.lineage_record = lineage_record

    @contextmanager
    def checkpoints(self, directory, identity, execution):
        yield RecoveryCheckpoints(directory, self.run, identity, self.emit, self.writer, self.settings,
                                  execution, self.source_store, self.lineage_record)


def continuation(root, project, work, source_store, record, request, *, http, info, source_attempt, started):
    run_id = source_store.identity["config"]["run_id"]
    cap_token = f"{run_id}:{BRANCH}:through:{CAP}"
    require(isinstance(request, dict) and request.get("token") == cap_token
            and isinstance(request.get("approval"), str) and request["approval"].strip(),
            f"Enter a new attempt approval and the token {cap_token}.")
    budget = launch.ManualBudget(request["budget"], run_id, started)
    require(not budget.pause(), "The attempt allowance is at its pause reserve.")
    validation_path = receipt_path(root, run_id)
    require(validation_path.is_file(), "Run successful selective-FP32 CUDA validation on this A100 first.")
    acceptance = manual.read_record(validation_path)
    result = acceptance["result"]
    stress = result["fusion_stress"]
    require(acceptance["lineage"] == record and acceptance["runtime_id"] == launch.runtime_id()
            and result["start_cursor"] == START and result["stop_cursor"] == STOP
            and result["successful_updates"] == WINDOWS and result["final_optimizer_step"] == START_STEP + WINDOWS
            and result["amp_overflows"] == 0 and result["target"]["image_id"] == FRAME
            and result["target"]["zero_based"] == POSITION
            and result["target"]["optimizer_step_before"] == BASELINE_STEP
            and set(result["target"]["heads"]) == {"aux1", "aux2", "aux3", "fused"}
            and all(item["valid_logits"]["nonfinite"] == 0 and item["bce_fp32"]["nonfinite"] == 0
                    and item["dice_fp32"]["nonfinite"] == 0 for item in result["target"]["heads"].values())
            and set(result["target"]["activations"]) == set(TRAIN_PRECISION_SCOPE)
            and all(item == {"input_dtype": "torch.float32", "dtype": "torch.float32", "nonfinite": 0}
                    for item in result["target"]["activations"].values())
            and stress["protocol"] == STRESS_PROTOCOL and stress["device"] == "cuda"
            and stress["fp16_nonfinite"] > 0 and 0 < stress["input_abs_max"] <= 1300
            and stress["successful_updates"] == 1 and stress["finite_loss"] is True
            and stress["finite_gradients"] is True and stress["finite_optimizer_state"] is True
            and set(stress["selective"]) == set(TRAIN_PRECISION_SCOPE)
            and all(item == {"input_dtype": "torch.float32", "dtype": "torch.float32", "nonfinite": 0}
                    for item in stress["selective"].values()),
            "CUDA acceptance differs from the authorized branch.")
    source_run = root / "runs" / run_id
    original_attempt = source_run / "attempts" / source_attempt
    prior = manual.read_record(original_attempt / "authorization.json")
    runtime_receipt = manual.read_record(original_attempt / "runtime.json")
    require(request["budget"]["approved_run_millicu"]
            == manual.read_record(source_run / "manual/last_attempt.json")["budget"]["approved_run_millicu"],
            "The original DNANet campaign ceiling differs from the supplied budget.")
    config = source_store.identity["config"]
    readiness = prior["readiness"] | {"precision": f"Same-A100 validation receipt {validation_path}",
                    "authorization": request["approval"], "budget": request["budget"]["approval"],
                    "manual_handoff": f"Original writer released at {acceptance['source_head']}"}
    execution = {key: prior[key] for key in ("run_id", "package_sha256", "initial_epochs", "initial_reviewed",
        "epoch5_review", "no_feasible_reviewed", "validation_batch_size", "workers", "pin_memory", "batch_approval",
        "benchmark_review", "precision_review")}
    execution.update(approval=request["approval"], epoch_authorization=f"{run_id}:through:{CAP}",
                     readiness=readiness, branch_approval_token=cap_token)
    settings = {"mode": "continue_authorized", "architecture": "dnanet", "run_id": run_id,
                "coordination": "manual", "resume_policy": "required", "authorize_training": True,
                "full_authorization": run_id, "target_gpu": "a100-40gb", "approved_gpu": "a100-40gb",
                "approved_validation_precision": "fp32", "physical_batch_size": config["physical_batch_size"],
                "accumulation_steps": config["accumulation_steps"], "max_epochs": config["max_epochs"],
                "pause_after_epoch": CAP, "checkpoint_interval_seconds": prior["checkpoint_interval_seconds"],
                "package_sha256": runtime_receipt["package"], "companion_sha256": runtime_receipt["companion"],
                "execution": execution, "migration": None}
    row = production.approved_row(settings)
    execution = row["full_execution"]
    roles, _ = cache.frozen_roles(project)
    cache.prepare_cache(root.parent.parent / cache.ARCHIVE, FULL_CACHE, roles, cache.mask_hashes(project, roles),
                        lambda event, **fields: print(event, fields, flush=True))
    require(not budget.pause(), "Full-cache verification used the available attempt allowance.")

    branch = root / "recovery_branches" / run_id / BRANCH
    control = branch / "manual"
    writer = RecoveryWriter(http, production.NOTEBOOK_IDS["dnanet"], acceptance["source_head"], source_attempt)
    writer.probe()
    attempt = uuid4().hex
    pointer = control / "last_attempt.json"
    previous = manual.read_record(pointer) if pointer.is_file() else None
    new_writer = previous is None
    require(not new_writer or not branch.exists(), "The branch has partial state. Review its journal before claiming.")
    base = {"run_id": run_id, "architecture": "dnanet", "attempt": attempt, "runtime": launch.runtime_id(),
            "worker": f"pid-{os.getpid()}", "recovery_branch": BRANCH}
    writer.claim(base, None, previous, new=new_writer)
    try:
        if new_writer:
            branch.mkdir(parents=True, exist_ok=False)
            control.mkdir()
            (branch / "attempts").mkdir()
            manual.publish_record(branch / "lineage.json", record)
        else:
            require(manual.read_record(branch / "lineage.json") == record, "Branch lineage differs.")
        local, remote = work / "recovery-attempts" / attempt, branch / "attempts" / attempt
        local.mkdir(parents=True, exist_ok=False)
        remote.mkdir(exist_ok=False)
        receipt = base | {"started_at": datetime.now(timezone.utc).isoformat(), "approval": request["approval"],
                          "budget": budget.plan, "validation_receipt": str(validation_path)}
        for path, value in ((remote / "manual_attempt.json", receipt), (pointer, receipt),
                            (remote / "runtime.json", info),
                            (remote / "authorization.json", execution)):
            writer.check(force=True)
            manual.publish_record(path, value)
        native_kernels = full.notebook_kernels

        def calibrated_kernels(notebook, slug):
            kernels, model_name, sample_name, code = native_kernels(notebook, slug)
            constructor = kernels[model_name]
            kernels[model_name] = lambda **kwargs: install(constructor(**kwargs))
            return kernels, model_name, sample_name, code

        with launch.AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
            managed = RecoveryAttempt(remote, log, budget, writer, settings, "a100-40gb", source_store=source_store,
                                      lineage_record=record)
            managed.emit("e01_writer_claimed", attempt_id=attempt, gpu="a100-40gb", **budget.telemetry())
            paths = {"project_root": project, "manifest": project / cache.PARENT, "full_dataset_root": FULL_CACHE,
                     "output_root": local / "output", "checkpoint_root": local / "checkpoint"}
            try:
                full.notebook_kernels = calibrated_kernels
                return full.run_worker(row, paths, {"environment": row["environment"]},
                                       project / "notebooks" / launch.NOTEBOOKS["dnanet"], "dnanet", attempt,
                                       managed=managed)
            except BaseException:
                managed.emit("worker_exception", traceback=traceback.format_exc())
                raise
            finally:
                full.notebook_kernels = native_kernels
    finally:
        writer.release_branch()
        print("e01_dnanet_recovery_writer_released", attempt, flush=True)

