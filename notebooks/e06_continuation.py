"""Continue the E06 scientific run from its approved epoch-one recovery."""

import json
import socket
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import e01_colab_data as cache_data
import e01_full_protocol as protocol
import training_state as training
from e01_colab_launch import AttemptLog
from e01_colab_manual import (MountedCheckpoints, MountedGenerations, authorize_resume, attempt_paths,
                              check_mount, read_record)
from e01_full_checkpoints import Checkpoints
from e01_full_training import notebook_kernels
from segformer_bn import METHOD, TRAIN_IDS, evaluation_record
from segformer_full_training import SegFormerFullRun
from supplementary_training import (CODE, CONFIG_PATH, frozen_config, initialization,
                                    numerical_identity, prepare_segformer, scientific_execution)


PROJECT = Path(__file__).resolve().parents[1]
LINEAGE_PATH = PROJECT / "outputs/supplementary/E06/E06_CONTINUATION_LINEAGE.json"
LINEAGE = json.loads(LINEAGE_PATH.read_text(encoding="utf-8"))
RUN_ID = LINEAGE["run_id"]
LINEAGE_ID = LINEAGE["lineage_id"]
DIAGNOSTIC_PATH = LINEAGE_PATH.with_name("E06_DIAGNOSTIC_RELEASE.json")


def verified_json(path, digest):
    if training.manifest_digest(path) != digest:
        raise ValueError(f"Recovery input failed SHA-256 verification: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_runtime(run, device, kernels=None):
    path = run / "manual/generations/full_run.json"
    owner = verified_json(path, LINEAGE["source"]["identity_file_sha256"])
    expected = owner["identity"]["runtime"]
    if kernels is None:
        kernels, _, _, _ = notebook_kernels(PROJECT / "notebooks/07_SegFormer.ipynb", "segformer")
    runtime = json.loads(json.dumps(numerical_identity(device, "Colab", kernels)))
    if runtime != expected:
        fields = sorted(key for key in runtime.keys() | expected.keys() if runtime.get(key) != expected.get(key))
        raise ValueError(f"Exact E06 resume requires the original numerical runtime. Mismatched fields: {fields}")
    return runtime


def load_source(run):
    journal = run / "manual/generations"
    expected = LINEAGE["source"]
    for name, key in (("full_run.json", "identity_file_sha256"), ("commit-0.json", "commit_sha256")):
        if training.manifest_digest(journal / name) != expected[key]:
            raise ValueError(f"Original E06 journal differs: {name}")
    owner = read_record(journal / "full_run.json")
    commit = read_record(journal / "commit-0.json")
    reference = commit["refs"]["last.pt"]
    source = {key: reference[key] for key in ("id", "sequence", "sha256")} | {"owner": owner["uuid"]}
    if (source != expected["parent"] or commit["sequence"] != source["sequence"]
            or commit["owner"] != owner["uuid"] or commit["identity_sha256"] != owner["identity_sha256"]
            or protocol.fingerprint(owner["identity"]) != owner["identity_sha256"]
            or owner["identity"]["run_id"] != RUN_ID or "best.pt" in commit["refs"]):
        raise ValueError("Expected the original E06 generation eight and failed selection.")
    reader = Checkpoints(journal, owner["identity"], lambda *args, **kwargs: None)
    reader.owner = owner
    saved = reader.load(reference)
    history = verified_json(run / "attempts" / expected["attempt"] / "reports/history.json",
                            expected["history_sha256"])
    if (saved["history"] != history or saved["phase"] != "epoch_complete" or saved["completed_epoch"] != 1
            or saved["best_generation"] is not None or saved["progress"] != protocol.initial_progress()
            or history[0]["feasible"] or saved["global_optimizer_step"] != 6757):
        raise ValueError("Generation eight does not contain the verified epoch-one training state.")
    return saved


def seed_recovery(store, scheduler, saved):
    approved = LINEAGE["evaluation"]
    evaluation = verified_json(PROJECT / approved["path"], approved["sha256"])
    buffers = verified_json(PROJECT / approved["buffer_path"], approved["buffer_file_sha256"])
    source = LINEAGE["source"]["parent"]
    point = evaluation["operating_points"]["1.00"]["point"]
    observed = {key: point[key] for key in ("object_f1", "threshold", "pd", "object_precision", "fppi")}
    if (observed != approved["primary_point"] or evaluation["losses"]["loss"] != approved["loss"]
            or evaluation["frames"] != 3020 or evaluation["status"] != "evaluation_only_completed"
            or evaluation["role"] != "Full Epoch Selection"
            or evaluation["evaluation_id"] != approved["id"] or evaluation["run_id"] != RUN_ID
            or evaluation["epoch"] != 1 or evaluation["generation"] != source["id"]
            or evaluation["checkpoint_sha256"] != source["sha256"]
            or evaluation["buffer_sha256"] != approved["buffer_file_sha256"]
            or evaluation["recalibration"] != buffers or buffers["calibration_train_ids"] != list(TRAIN_IDS)
            or buffers["manifest"] != saved["identity"]["manifest"]
            or buffers["num_batches_tracked"] != saved["model"]["decoder.fusion.1.num_batches_tracked"].item()
            or evaluation["new_optimizer_updates"] != 0 or not evaluation["trainable_parameters_bitwise_unchanged"]):
        raise ValueError("The supplied evaluation differs from the approved E06 recovery.")
    scheduler.load_state_dict(saved["scheduler"])
    progress = protocol.initial_progress()
    old_epoch = scheduler.last_epoch
    if not protocol.observe_epoch(progress, scheduler, 1, point):
        raise ValueError("The accepted recovery must initialize model selection.")
    if (old_epoch != 0 or scheduler.last_epoch != 1 or scheduler.num_bad_epochs != 0
            or scheduler.best != float(protocol.score(point))
            or scheduler.get_last_lr() != saved["learning_rates"]
            or [group["lr"] for group in scheduler.optimizer.param_groups] != saved["learning_rates"]):
        raise ValueError("The recovery changed learning rates or observed the baseline more than once.")
    state = evaluation_record(buffers["buffers"], 1, buffers["spatial_count_per_channel"], source)
    state.update(sweep_all_tolerances=evaluation["sweep_all_tolerances"],
                 verified_recovery={"evaluation_id": approved["id"], "sha256": approved["sha256"],
                                    "original_history_sha256": LINEAGE["source"]["history_sha256"]})
    original = saved["history"][0]
    row = {key: value for key, value in original.items()
           if key.startswith("train_") or key in {"epoch", "learning_rate", "next_learning_rate",
                                                  "amp_overflows", "optimizer_attempts", "global_optimizer_step"}}
    row.update(evaluation_label="Full Epoch Selection", evaluation_origin=approved["id"],
               evaluation_method=METHOD, evaluation_buffers_sha256=state["buffers_sha256"],
               val_images=evaluation["frames"], val_time_s=evaluation["elapsed_s"],
               **{f"val_{key}": value for key, value in evaluation["losses"].items()},
               **{key: evaluation[key] for key in ("points", "operating_points", "fixed", "sensitivity")},
               **{f"val_{key}": point[key] for key in ("object_f1", "fppi", "pd", "threshold", "pixel_f1")},
               val_fixed_object_f1=evaluation["fixed"]["object_f1"],
               val_fixed_threshold=evaluation["fixed"]["threshold"],
               best_checkpoint=True, feasible=True, missing_reason=None, without_improvement=0, early_stopped=False)
    baseline = saved | {"scheduler": scheduler.state_dict(), "progress": progress, "history": [row],
                        "pause_reason": None, "segformer_evaluation": state}
    return store.save(baseline, improved=True)


def diagnostic_interval(settings, release):
    interval = settings.get("checkpoint_interval_seconds", 900)
    if type(interval) is not int or interval not in (900, release["diagnostic_checkpoint_interval_seconds"]):
        raise PermissionError("Use the existing interval or the approved 120-second diagnostic interval.")
    if interval == 120 and settings.get("checkpoint_interval_approval") != release["checkpoint_interval_approval"]:
        raise PermissionError("The 120-second interval requires the explicit E06 checkpoint approval token.")
    return interval


def diagnostic_journal_identity(journal, candidate, release):
    owner_path = journal / "full_run.json"
    if training.manifest_digest(owner_path) != release["journal_owner_file_sha256"]:
        raise ValueError("The diagnostic deployment only supports the verified E06 recovery journal.")
    owner = read_record(owner_path)
    identity = owner["identity"]
    compatible = candidate | {"package_sha256": release["legacy_package_sha256"],
                             "code": candidate["code"] | {"e06_continuation.py": release["legacy_runner_sha256"]}}
    if (owner["identity_sha256"] != release["journal_identity_sha256"]
            or protocol.fingerprint(identity) != owner["identity_sha256"]
            or protocol.fingerprint(compatible) != owner["identity_sha256"]):
        raise ValueError("The diagnostic release must preserve the original scientific checkpoint identity.")
    baseline = release["retained_baseline"]
    path = journal / "generations" / f"{baseline['id']}.pt"
    if path.stat().st_size != baseline["bytes"] or training.manifest_digest(path) != baseline["sha256"]:
        raise ValueError("The pinned generation 9 baseline differs.")
    return identity


def run_e06(settings, cache, *, device, durable, work, deadline, package_sha256, diagnostics=None):
    config = frozen_config("segformer-imagenet")
    execution = scientific_execution(settings, config)
    if (settings["mode"], settings["run_id"], settings["epoch_limit"], settings.get("reviewed_epochs")) != (
            "resume", RUN_ID, 5, [1]):
        raise PermissionError("This continuation covers only E06 epochs 2–5.")
    durable, work = Path(durable), Path(work)
    check_mount(durable)
    original = durable / "E06/runs" / RUN_ID
    run = original / "recovery-lineages" / LINEAGE_ID
    attempt = uuid.uuid4().hex
    base = {"run_id": RUN_ID, "attempt": attempt, "runtime": socket.gethostname()}
    confirmation = settings.get("replacement")
    new_branch = not run.exists()
    release = json.loads(DIAGNOSTIC_PATH.read_text(encoding="utf-8")) if diagnostics else None
    interval = diagnostic_interval(settings, release) if release else 900
    if release and new_branch:
        raise PermissionError("The diagnostic deployment requires the existing recovery lineage.")
    if new_branch:
        previous = read_record(original / "manual/last_attempt.json")
        if previous["attempt"] != LINEAGE["source"]["attempt"]:
            raise PermissionError("Expected the recorded epoch-one Colab attempt.")
        authorize_resume(RUN_ID, base["runtime"], previous, confirmation)

    saved = load_source(original)
    original_identity = saved["identity"]
    roles, manifests = cache_data.frozen_roles(PROJECT)
    config["initialization"], _, transfer_module = initialization("segformer-imagenet", None, print)
    cache = protocol.verify_cache(cache, roles)
    stack, kernels, data, hashes = prepare_segformer(config, device, cache, roles)
    check_runtime(original, device, kernels)
    if (protocol.fingerprint(config) != protocol.fingerprint(original_identity["config"])
            or manifests != original_identity["manifest"]
            or protocol.fingerprint(cache_data.mask_hashes(PROJECT, roles)) != original_identity["known_mask_hashes"]
            or cache_data.ARCHIVE_SHA256 != original_identity["archive_sha256"]
            or any(original_identity["code"][name] != digest for name, digest in hashes.items())):
        raise ValueError("Frozen E06 training, dataset or notebook kernels differ.")
    names = (*CODE, CONFIG_PATH.name, transfer_module, "e06_continuation.py",
             "segformer_bn.py", "segformer_full_training.py")
    identity = original_identity | {
        "code": hashes | {name: training.manifest_digest(PROJECT / "notebooks" / name) for name in names},
        "package_sha256": package_sha256, "recovery_parent": LINEAGE["source"]["parent"],
        "recovery_lineage": LINEAGE_ID, "recovery_manifest_sha256": training.manifest_digest(LINEAGE_PATH),
        "segformer_evaluation": METHOD,
    }
    journal = run / "manual/generations"
    if release:
        identity = diagnostic_journal_identity(journal, identity, release)
        diagnostics.update(checkpoint_interval_seconds=interval, deployment_package_sha256=package_sha256,
                           latest_verified_checkpoint=release["retained_baseline"])
    run.parent.mkdir(exist_ok=True)
    with attempt_paths(work, run, base, new=new_branch, confirmation=confirmation,
                       approval=execution["approval"], budget=settings["budget"]) as (local, mounted):
        output = mounted / "reports"
        output.mkdir()
        staging = local / "checkpoints"
        staging.mkdir()
        if diagnostics:
            diagnostics.bind(output, base)
        capture = diagnostics.capture_failure() if diagnostics else nullcontext()
        with AttemptLog(local / "events.jsonl", mounted / "events.jsonl", base) as log, capture:
            store = MountedCheckpoints(staging, journal, identity, log.emit)
            if release:
                store.backend = DiagnosticGenerations(journal, release["retained_baseline"]["id"])

            def emit(event, **fields):
                if diagnostics and event in {"resume", "checkpoint_verified"}:
                    diagnostics.update(latest_verified_checkpoint=store.source)
                log.emit(event, **fields)

            store.emit = emit

            def check_owner():
                try:
                    pointer = read_record(run / "manual/last_attempt.json")
                    if pointer["attempt"] != attempt or pointer["runtime"] != base["runtime"]:
                        raise PermissionError("This Colab attempt lost E06 recovery lineage ownership.")
                except Exception:
                    if diagnostics:
                        diagnostics.update(operation="verify_mounted_run_ownership")
                    raise

            def pause_request():
                check_owner()
                if (original / "pause.request").is_file() or (run / "pause.request").is_file():
                    return "operator_pause"
                if time.monotonic() >= deadline:
                    return "session_time_limit"
                return None

            store.check_owner = check_owner
            training.write_json(output / "authorization.json", execution | {
                "runtime_review": settings["runtime_review"], "budget": settings["budget"],
                "replacement": confirmation, "recovery_lineage": LINEAGE_ID,
                "checkpoint_interval_seconds": interval,
                "checkpoint_interval_approval": settings.get("checkpoint_interval_approval"),
                "deployment_package_sha256": package_sha256,
                "checkpoint_identity_sha256": store.identity_digest,
            })
            if not release and not any(store.backend.records()):
                # An interruption before the first published commit can leave an empty journal.
                store.backend = RecoveryBootstrap(journal)
                store.open(new=True)
                seed_recovery(store, stack[2], saved)
                # fit verifies the published generation in the same way as a replacement VM.
            del saved
            runner = DiagnosticSegFormerRun if diagnostics else SegFormerFullRun
            options = {"diagnostics": diagnostics} if diagnostics else {}
            trainer = runner(*stack, device, config, kernels, data, store, output, emit, interval=interval,
                             pause_request=pause_request, **options)
            return trainer.fit(execution, new=False)


class RecoveryBootstrap(MountedGenerations):
    def initialize(self):
        self.directory.mkdir(exist_ok=True)
        self.objects.mkdir(exist_ok=True)


class DiagnosticGenerations(MountedGenerations):
    def __init__(self, directory, baseline):
        super().__init__(directory)
        self.baseline = baseline

    def rotate(self, retained):
        super().rotate(retained | {self.baseline})


class DiagnosticSegFormerRun(SegFormerFullRun):
    def __init__(self, *args, diagnostics, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostics = diagnostics
        self.read_train_sample = self.data["train_sample"]
        self.data = self.data | {"train_sample": self.load_train_sample}

    def note_position(self, **fields):
        self.diagnostics.update(epoch=self.state["epoch"], phase=self.state["phase"],
                                samples=self.cursor["samples"], optimizer_step=self.state["global_optimizer_step"],
                                **fields)

    def load_train_sample(self, index, flip):
        operation = "load_train_sample" if self.state["phase"] == "train" else "load_recalibration_sample"
        self.note_position(operation=operation, active_train_sample_id=self.data["train_ids"][index])
        return self.read_train_sample(index, flip)

    def before_window(self, window, **kwargs):
        self.note_position(operation="before_optimizer_window",
                           window_sample_ids=[m["image_id"] for batch in window for m in batch["metadata"]])
        super().before_window(window, **kwargs)
        self.note_position(operation="optimizer_window")

    def after_window(self, window, **kwargs):
        self.note_position(operation="commit_optimizer_window")
        try:
            super().after_window(window, **kwargs)
        finally:
            self.note_position()
        self.note_position(operation="between_optimizer_windows", active_train_sample_id=None, window_sample_ids=[])

    def progress(self, phase, samples, total, **kwargs):
        self.note_position(progress_phase=phase, progress_samples=samples)
        super().progress(phase, samples, total, **kwargs)

    def validate_recalibrated(self, *args, **kwargs):
        self.note_position(operation="recalibrate_then_validate")
        return super().validate_recalibrated(*args, **kwargs)

    def validation_progress(self, profile, sums, pixels):
        self.note_position(operation="validate_recalibrated", validation_samples=profile.images)
        super().validation_progress(profile, sums, pixels)
