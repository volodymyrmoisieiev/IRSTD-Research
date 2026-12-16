# Run third. A fresh Configuration authorization arms one attempt.
UNET_EXECUTION_WORKER = r"""
import json
import sys
from pathlib import Path

import e01_colab_production as production
import e01_full_training as full
import unet_numerical_recovery as recovery
import UNet_Drive_Fence_v1 as fence

launch, protocol = production.launch, production.protocol
run_id = launch.RUN_IDS["unet"]
final_epoch = 12
token = f"{run_id}:through:{final_epoch}"
review_policy = "uninterrupted_through_e12"
original_boundary_status = protocol.boundary_status
original_kernels = full.notebook_kernels
active = {}


def approved_e12(settings):
    execution = settings["execution"]
    if (settings["architecture"] != "unet" or settings["run_id"] != run_id
            or settings["mode"] != "continue_authorized"
            or settings.get("target_gpu") != "l4" or settings.get("approved_gpu") != "l4"
            or settings.get("coordination") != "manual"
            or settings.get("max_epochs") != final_epoch or settings.get("pause_after_epoch") != final_epoch
            or execution.get("epoch_authorization") != token
            or execution.get("review_pause_policy") != review_policy):
        raise PermissionError("The uninterrupted worker requires explicit fenced U-Net authorization through E12.")
    method = execution.get("precision_recovery") or {}
    if (method != settings.get("precision_recovery") or method.get("version") != recovery.VERSION
            or method.get("precision") != "bf16" or method.get("worker_sha256") != recovery.training.manifest_digest(recovery.__file__)
            or not execution.get("approval", "").endswith(f"{token}:{recovery.VERSION}")
            or not production.torch.cuda.is_bf16_supported(including_emulation=False)):
        raise PermissionError("The accepted native L4 BF16 implementation and explicit recovery authorization are required.")
    publication = execution.get("checkpoint_publication") or {}
    if (publication != settings.get("checkpoint_publication") or publication.get("version") != fence.VERSION
            or publication.get("worker_sha256") != recovery.training.manifest_digest(fence.__file__)):
        raise PermissionError("The accepted U-Net checkpoint publication worker is required.")
    # The common launcher validates readiness, resume mode, package binding and scientific configuration.
    return launch.approved_row(settings)


def boundary_e12(config, execution, epoch, progress):
    if (config["model"] == "unet" and config["run_id"] == run_id and config["max_epochs"] == final_epoch
            and execution.get("epoch_authorization") == token
            and execution.get("review_pause_policy") == review_policy):
        # Suppress the review gates only in this decision. The real review record stays untouched.
        execution = execution | {"initial_reviewed": [config["initial_epochs"]],
                                 "no_feasible_reviewed": [protocol.STOPPING["no_feasible_review_epoch"]]}
    return original_boundary_status(config, execution, epoch, progress)


class UNetE12Checkpoints(production.ProductionCheckpoints):
    def open(self, *, new, verify_state=None):
        if new:
            return super().open(new=True, verify_state=verify_state)
        if self.writer.head != self.settings["resume_head"]:
            raise PermissionError("The checkpoint watermark changed after U-Net authorization.")
        execution = self.execution
        if self.settings["resume_completed_epoch"] < 5:
            # Let the pinned opener verify the early checkpoint under its legacy E5 guard.
            self.execution = execution | {"pause_after_epoch": 5}
        try:
            return super().open(new=False, verify_state=verify_state)
        finally:
            self.execution = execution

    def verify_head(self):
        super().verify_head()
        committed = fence.committed_reference(self.read_records(), self.writer.head, self.owner["uuid"])
        if self.source != committed or committed != self.settings["resume_checkpoint"]:
            raise PermissionError("The restored checkpoint differs from the authorized U-Net generation.")

    def save(self, state, *, improved=False):
        method = self.settings["precision_recovery"]
        lineage = {key: method[key] for key in ("version", "precision", "source", "worker_sha256", "receipt_sha256")}
        return super().save(state | {"unet_recovery": lineage | {"scaler_active": False}}, improved=improved)


class UNetRecoveryRun(recovery.RecoveryRun):
    def fit(self, execution, *, new, finalize_only=False):
        active["run"] = self
        return super().fit(execution, new=new, finalize_only=finalize_only)

    def before_window(self, window, **fields):
        active["window"] = window
        return super().before_window(window, **fields)


def failure_artifact(sample, error):
    run = active["run"]
    batch = sample["batch"]
    offset = next(i for i, item in enumerate(active["window"]) if item is batch)
    active["failure"] = {"sample": batch["metadata"][0], "cursor": run.cursor["samples"] + offset,
                         "optimizer_step": run.state["global_optimizer_step"], "reason": str(error)}


def recovery_kernels(notebook, slug):
    kernels, *rest = original_kernels(notebook, slug)
    if slug != "unet":
        raise PermissionError("This numerical worker is restricted to U-Net.")
    recovery.bind_kernels(kernels, "bf16", failure_artifact)
    return kernels, *rest


if __name__ == "__main__":
    production.approved_row = approved_e12
    production.DriveWriter = fence.ReconciledWriter
    protocol.boundary_status = boundary_e12
    production.ProductionCheckpoints = UNetE12Checkpoints
    full.FullRun, full.notebook_kernels = UNetRecoveryRun, recovery_kernels
    request = json.load(sys.stdin)
    try:
        print(json.dumps(production.main(request), indent=2, default=str), flush=True)
    except FloatingPointError as error:
        import uuid

        run = active.get("run")
        evidence = {"reason": str(error), "precision": "bf16", **active.get("failure", {})}
        if run is not None and run.state is not None:
            evidence.update(epoch=run.state["epoch"], committed=run.store.source,
                            completed_group_cursor=run.cursor["samples"])
        folder = Path(request["settings"]["local_work_root"]) / "diagnostics"
        folder.mkdir(exist_ok=True)
        recovery.training.write_json(folder / f"production-abort-{uuid.uuid4().hex}.json", evidence)
        raise
"""


def unet_execute(armed):
    unet_require(armed is not None, "Run U-Net Configuration and authorize this attempt first.")
    report = unet_ready()
    settings = armed["settings"]
    execution = settings["execution"]
    gpu = report["steps"]["runtime"]["gpu_type"]
    unet_require(armed["boot"] == unet_boot() and armed["readiness_sha256"] == unet_sha(UNET_REPORT)
                 and (unet_sha(UNET_LEDGER) if UNET_LEDGER.is_file() else None) == armed["ledger_sha256"],
                 "Preparation, runtime or campaign accounting changed after authorization. Rerun Configuration.")
    unet_require(settings["authorize_training"] is True and settings["run_id"] == UNET_RUN
                 and gpu in UNET_GPU_TYPES and settings["target_gpu"] == settings["approved_gpu"] == gpu
                 and settings["pause_after_epoch"] == settings["max_epochs"] == UNET_FINAL_EPOCH
                 and execution["epoch_authorization"] == f"{UNET_RUN}:through:{UNET_FINAL_EPOCH}"
                 and execution["review_pause_policy"] == UNET_REVIEW_POLICY
                 and settings["precision_recovery"] == execution["precision_recovery"] == report["steps"]["recovery"]
                 and settings["checkpoint_publication"] == execution["checkpoint_publication"] == report["steps"]["publication"],
                 "Run-bound authorization through E12 is missing.")
    current, previous = unet_worker("writer", full_check=True), armed["writer"]
    unet_require(all(current.get(key) == previous.get(key) for key in ("file_id", "state", "writer", "head", "attempt", "verified"))
                 and not current.get("operator_pause_present"), "U-Net writer or checkpoint changed after authorization.")
    unet_require(unet_recovery_evidence(report, current) == settings["precision_recovery"],
                 "The numerical recovery evidence changed after authorization.")

    manifest = unet_stage()
    plan = settings["budget"]
    runtime_elapsed = time.monotonic() - armed["recorded_monotonic"]
    allowance_seconds = plan["attempt_millicu"] * 3.6 / plan["cu_per_hour"]
    unet_require(runtime_elapsed + SAFE_PAUSE_SECONDS < allowance_seconds,
                 "Time since Configuration reached the attempt's safe-pause reserve. Refresh the budget.")
    ledger = {key: armed[key] for key in ("boot", "elapsed_seconds", "recorded_monotonic",
                                          "accounting_rate", "start_head", "gpu_type", "prior_spent_millicu")}
    unet_write(UNET_LEDGER, ledger)

    request = {"project": str(UNET_PROJECT), "manifest": manifest, "settings": settings,
               "started": armed["recorded_monotonic"]}
    with TemporaryDirectory(dir=UNET_WORK) as scratch:
        worker_root = Path(scratch)
        for name in UNET_MEMBERS:
            (worker_root / name).write_bytes((UNET_COMPANION / name).read_bytes())
        unet_stage_worker(worker_root, UNET_FENCE_MEMBER, UNET_FENCE_SHA)
        staged_recovery = worker_root / "unet_numerical_recovery.py"
        staged_recovery.write_bytes((UNET_ROOT / "packages" / UNET_RECOVERY_MEMBER).read_bytes())
        unet_require(unet_sha(staged_recovery) == UNET_RECOVERY_SHA, "The staged recovery worker differs.")
        request_path = worker_root / "request.json"
        unet_write(request_path, request)
        launcher = worker_root / "unet_e12_worker.py"
        launcher.write_text(UNET_EXECUTION_WORKER, encoding="utf-8")
        command = [sys.executable, "-u", str(launcher)]
        with request_path.open("rb") as stream:
            unet_stream(command, cwd=worker_root, environment=unet_environment({}, worker_root), request=stream)

    final = unet_worker("writer", full_check=True)
    unet_require(final["state"] == "released" and final["gpu"] == gpu and final["attempt"] != current.get("attempt"),
                 "Production returned but the new attempt's canonical writer release could not be verified.")
    state, status = final["verified"], final["status_export"]
    unet_require(status and status["completed_epoch"] == state["completed_epoch"]
                 and status["checkpoint"] == state["checkpoint"],
                 "Production status disagrees with the read-back committed checkpoint.")
    completed = state["completed_epoch"]
    unet_require(0 <= completed <= UNET_FINAL_EPOCH, f"Committed E{completed} exceeds the authorized E12 boundary.")
    if completed == UNET_FINAL_EPOCH:
        terminal = {"maximum_epochs": "Completed", "early_stopping": "Completed", "no_feasible_candidate": "Ended"}
        unet_require(terminal.get(status["reason"]) == status["status"]
                     and state["checkpoint"]["phase"] == "epoch_complete",
                     "E12 needs an epoch-complete checkpoint and terminal status.")
        print(f"E{completed} committed | {status['status']}: {status['reason']} | writer released. "
              f"Results: {final['path']}/attempts/{final['attempt']}/.", flush=True)
    else:
        unet_require(status["status"] == "Paused" and status["reason"] not in {"initial_review", "no_feasible_review"},
                     "Production returned an unexpected status before E12.")
        print(f"Paused with E{completed} complete | {status['reason']} | committed generation "
              f"{state['checkpoint']['id']} | writer released. Reconcile before reauthorizing.", flush=True)
    unet_write(UNET_WORK / "last_execution.json", {"verified_utc": unet_now(), "authorized_cap": UNET_FINAL_EPOCH,
                                                   "readiness_sha256": armed["readiness_sha256"], **final})


if __name__ == "__main__":
    if "unet_configure" not in globals():
        raise RuntimeError("Run Automated Preparation and Configuration in this runtime first.")
    authorized_attempt, UNET_ARMED = UNET_ARMED, None
    unet_execute(authorized_attempt)
