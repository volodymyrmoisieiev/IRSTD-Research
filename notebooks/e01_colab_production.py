"""U-Net and DNANet Colab operations over the unchanged E01 v1.1.1 kernels."""

import json
import os
import re
import shutil
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_full_protocol as protocol
import training_state as training
from drive_conditional import NOTEBOOK, ConditionalDriveFile, verify_disposable_drive
from e01_full_checkpoints import REJECTED, valid_id


GPU_TYPES = {"t4": (7, 5), "l4": (8, 9), "a100-40gb": (8, 0), "a100-80gb": (8, 0)}
NOTEBOOK_IDS = {"unet": os.getenv("IRSTD_UNET_NOTEBOOK_ID", ""), "dnanet": os.getenv("IRSTD_DNANET_NOTEBOOK_ID", "")}
WRITER_KEY, HEAD_KEY = "e01_full_writer_v1", "e01_full_head_v1"
GPU_WARNING = "Cross-GPU continuation cannot guarantee bitwise reproducibility."


def gpu_type(name, capability, total_bytes=None):
    found = re.search(r"\b(T4|L4|A100)\b", name, re.I)
    if not found:
        raise ValueError(f"Unsupported GPU: {name}")
    kind = found[1].lower()
    if kind == "a100":
        advertised = re.search(r"\b(40|80)\s*GB\b", name, re.I)
        size = None
        if total_bytes is not None:
            gib = total_bytes / 1024**3
            size = 40 if 36 <= gib <= 42 else 80 if 75 <= gib <= 82 else None
        if total_bytes is None and advertised:
            size = int(advertised[1])
        if size is None or (advertised and size != int(advertised[1])):
            raise ValueError(f"Unverified A100 memory profile: {name}, {total_bytes} bytes")
        kind = f"a100-{size}gb"
    if tuple(capability) != GPU_TYPES[kind]:
        raise ValueError(f"Unexpected compute capability for {name}: {capability}")
    return kind


def runtime_gpu(info, target="auto"):
    kind = gpu_type(info["gpu"], info["capability"], info["total_vram_bytes"])
    if target not in ("auto", kind):
        raise PermissionError(f"Expected GPU {target}, assigned {kind} ({info['gpu']}).")
    return kind


def gpu_from_fingerprint(runtime):
    (name, capability), = runtime["cuda_devices"]
    return gpu_type(name, capability)


def migration_token(run_id, source, target, ref):
    return f"{run_id}:{source}-to-{target}:{ref['id']}:{ref['sha256']}"


def verify_transition(run_id, source_runtime, current_runtime, source_gpu, target_gpu, reference, approval):
    differences = {key for key in source_runtime.keys() | current_runtime.keys()
                   if source_runtime.get(key) != current_runtime.get(key)}
    if source_gpu == target_gpu:
        if differences:
            raise ValueError(f"Same-GPU numerical environment differs: {', '.join(sorted(differences))}")
        return None
    unexpected = differences - {"cuda_devices", "driver"}
    if unexpected:
        raise ValueError(f"Migration changes frozen numerical settings: {', '.join(sorted(unexpected))}")
    token = migration_token(run_id, source_gpu, target_gpu, reference)
    if (not isinstance(approval, dict) or approval.get("token") != token
            or not isinstance(approval.get("evidence"), str) or not approval["evidence"].strip()):
        raise PermissionError(f"Cross-GPU migration requires token {token} and explicit review evidence. {GPU_WARNING}")
    return {"source_gpu": source_gpu, "target_gpu": target_gpu, "source": reference,
            "runtime_changes": sorted(differences), "approval": approval, "reproducibility": GPU_WARNING}


def approved_row(settings):
    if settings["architecture"] not in NOTEBOOK_IDS or settings.get("target_gpu") not in {"auto", *GPU_TYPES}:
        raise ValueError("Use a U-Net or DNANet entrypoint and a supported GPU selection.")
    if settings.get("approved_gpu") not in GPU_TYPES:
        raise PermissionError("Record the actual GPU covered by the approved benchmark review.")
    if settings.get("coordination") != "manual":
        raise ValueError("The E01 production entrypoints use Drive-fenced coordination.")
    row = launch.approved_row(settings)
    execution = row["full_execution"]
    cap = execution["pause_after_epoch"]
    if type(cap) is not int or not 1 <= cap <= row["max_epochs"]:
        raise PermissionError("Supply an explicit attempt epoch cap within the frozen scientific budget.")
    expected = f"{row['run_id']}:through:{cap}"
    if execution.get("epoch_authorization") != expected:
        raise PermissionError(f"Record explicit authorization {expected}.")
    if execution["mode"] == "initial" and cap != execution["initial_epochs"]:
        raise PermissionError("Initial execution ends at its protocol review in epochs 1–3.")
    review = execution.get("epoch5_review")
    if cap > 5 and (not isinstance(review, str) or not review.strip()):
        raise PermissionError("Record the completed epoch 5 review before authorizing a later cap.")
    return row


class DriveWriter:
    """Fail closed unless Drive enforces conditional writes, as in the E06 runner."""

    def __init__(self, http, file_id, **transport_options):
        self.transport = ConditionalDriveFile(http, file_id, **transport_options)
        self.transport_options = transport_options
        self.capability_verified = False
        self.owner = self.head = None
        self.checked_at = float("-inf")

    def read(self):
        return self.transport.read()

    def update(self, etag, properties, changes, *, operation):
        self.transport.update(etag, properties, changes, operation=operation)

    def claim(self, base, confirmation, previous, *, new):
        if not self.capability_verified:
            raise PermissionError("A disposable E01 Drive fencing check is required in this session.")
        etag, properties, values = self.read()
        current = values.get(WRITER_KEY)
        if new and (current or previous or values.get(HEAD_KEY)):
            raise FileExistsError("This scientific run already has an attempt or checkpoint lineage.")
        if not new:
            if current:
                attempt, _, status = current.partition(":")
                if not valid_id(attempt) or status not in {"held", "released"}:
                    raise PermissionError("Invalid Drive writer record.")
                if status == "held":
                    valid_handoff = (isinstance(confirmation, dict) and confirmation.get("previous_attempt") == attempt
                                     and confirmation.get("run_id") == base["run_id"]
                                     and confirmation.get("previous_runtime_stopped") is True
                                     and str(confirmation.get("evidence") or "").strip())
                    same_vm = previous and previous.get("attempt") == attempt and previous.get("runtime") == base["runtime"]
                    if not valid_handoff or same_vm:
                        raise PermissionError(f"Writer {attempt} is held. Verify termination before replacement.")
            else:
                if previous is None:
                    raise PermissionError("No preceding legacy attempt could be verified.")
                manual.authorize_resume(base["run_id"], base["runtime"], previous, confirmation)
        owner = f"{base['attempt']}:held"
        self.update(etag, properties, {WRITER_KEY: owner}, operation="claim_writer")
        self.owner = owner
        self.head = values.get(HEAD_KEY)

    def probe(self):
        self.capability_verified = False
        verify_disposable_drive(self.transport.http, NOTEBOOK, **self.transport_options)
        self.capability_verified = True

    def check(self, *, force=False):
        if not force and time.monotonic() - self.checked_at < 15:
            return None
        etag, properties, values = self.read()
        if not self.owner or values.get(WRITER_KEY) != self.owner:
            raise PermissionError("This attempt no longer holds the E01 Drive writer claim.")
        self.checked_at = time.monotonic()
        return etag, properties

    def checkpoint(self, reference, owner):
        etag, properties = self.check(force=True)
        head = f"{reference['sequence']}:{reference['id']}:{owner}"
        self.update(etag, properties, {HEAD_KEY: head}, operation="publish_checkpoint_watermark")
        self.head = head

    def release(self):
        etag, properties = self.check(force=True)
        self.update(etag, properties, {WRITER_KEY: self.owner.replace(":held", ":released")}, operation="release_writer")
        self.owner = None


class ArchiveGenerations(manual.MountedGenerations):
    def __init__(self, directory, archive, writer):
        super().__init__(directory)
        self.archive, self.writer = archive, writer
        self.protected = set()

    def payload(self, reference):
        old = super().payload(reference)
        if reference["role"] == "epoch" and not old.exists():
            return self.archive / f"{reference['id']}.pt"
        return old

    def persist(self, staged, reference):
        self.writer.check(force=True)
        super().persist(staged, reference)

    def publish(self, record):
        self.writer.check(force=True)
        super().publish(record)
        reference = next(ref for ref in record["refs"].values() if ref["sequence"] == record["sequence"])
        self.writer.checkpoint(reference, record["owner"])

    def rotate(self, retained):
        self.writer.check(force=True)
        super().rotate(retained | self.protected)


class ProductionCheckpoints(manual.MountedCheckpoints):
    def __init__(self, local, mounted, archive, identity, emit, writer, settings, gpu, execution):
        super().__init__(local, mounted, identity, emit)
        self.backend = ArchiveGenerations(mounted, archive, writer)
        self.check_owner = writer.check
        self.writer, self.settings, self.gpu, self.execution = writer, settings, gpu, execution
        self.active_runtime = self.identity["runtime"]
        self.migration = None

    def open(self, *, new, verify_state=None):
        self.writer.check(force=True)
        self.backend.archive.mkdir(exist_ok=True)
        if new:
            manual.publish_record(self.backend.archive / "legacy-generations.json", {"generations": []})
            return super().open(new=True, verify_state=verify_state)
        owner = manual.read_record(self.backend.directory / "full_run.json")
        original = owner["identity"]
        if original != (self.identity | {"runtime": original["runtime"]}):
            raise ValueError("E01 scientific configuration, code, initialization or role fingerprints differ.")
        self.identity, self.identity_digest = original, protocol.fingerprint(original)
        protected = self.backend.archive / "legacy-generations.json"
        if not protected.exists():
            existing = sorted(path.stem for path in self.backend.objects.glob("*.pt") if valid_id(path.stem))
            manual.publish_record(protected, {"generations": existing})
        self.backend.protected = set(manual.read_record(protected)["generations"])
        saved = super().open(new=False, verify_state=verify_state)
        self.verify_head()
        runtime = saved.get("e01_operational_runtime", self.identity["runtime"])
        source_gpu = saved.get("e01_operational_gpu") or gpu_from_fingerprint(runtime)
        token = migration_token(self.settings["run_id"], source_gpu, self.gpu, self.source)
        self.emit("e01_resume_source", gpu=source_gpu, target_gpu=self.gpu, generation=self.source["id"],
                  sha256=self.source["sha256"], epoch=saved["epoch"], cursor=saved["cursor"]["samples"],
                  migration_token=token if source_gpu != self.gpu else None)
        self.migration = verify_transition(self.settings["run_id"], runtime, self.active_runtime, source_gpu,
                                           self.gpu, self.source, self.settings.get("migration"))
        if self.migration:
            self.emit("e01_migration_authorized", **self.migration)
        completed, cap = saved["completed_epoch"], self.execution["pause_after_epoch"]
        if not self.execution.get("finalize_only"):
            if cap > 5 and completed < 5:
                raise PermissionError("Restore and review a completed epoch 5 before advancing past it.")
            if cap < saved["epoch"]:
                raise PermissionError("The attempt cap precedes the restored checkpoint epoch.")
        # Recover an archive receipt if the VM stopped just after its journal publication.
        for ref in {item["id"]: item for record in self.read_records() for item in record["refs"].values()
                    if item["role"] == "epoch"}.values():
            receipt = self.backend.archive / f"{ref['id']}.json"
            try:
                archived = (manual.read_record(receipt)["checkpoint"] == ref
                            and (self.backend.archive / f"{ref['id']}.pt").is_file())
            except (OSError, ValueError, KeyError):
                archived = False
            if not archived and ref["sequence"] <= self.source["sequence"]:
                try:
                    epoch_state = saved if ref == self.source else self.load(ref)
                except REJECTED:
                    continue
                self.archive_receipt(ref, epoch_state["completed_epoch"])
        return saved

    def verify_head(self):
        if self.writer.head is None:
            return
        sequence, identifier, owner = self.writer.head.split(":")
        sequence = int(sequence)
        if sequence < 1 or not valid_id(identifier) or owner != self.owner["uuid"]:
            raise PermissionError("Drive checkpoint watermark has invalid lineage.")
        if self.source["sequence"] > sequence or (self.source["sequence"] == sequence and self.source["id"] == identifier):
            return
        records = self.read_records()
        rejected_payload = any(ref["sequence"] == sequence and ref["id"] == identifier
                               for record in records for ref in record["refs"].values())
        slot = self.backend.directory / f"commit-{sequence % 2}.json"
        rejected_slot = slot.is_file() and not any(record["sequence"] % 2 == sequence % 2 for record in records)
        if self.source["sequence"] >= sequence or not (rejected_payload or rejected_slot):
            raise PermissionError("Mounted checkpoint journal is stale or disagrees with its Drive watermark.")

    def archive_receipt(self, reference, epoch):
        path = self.backend.archive / f"{reference['id']}.json"
        payload = self.backend.archive / f"{reference['id']}.pt"
        record = {"epoch": epoch, "checkpoint": reference, "identity_sha256": self.identity_digest}
        if path.is_file():
            try:
                present = manual.read_record(path)
            except (ValueError, OSError):
                present = None
            if present is not None and present != record:
                raise ValueError("Completed epoch archive receipt disagrees with its reference.")
            if present == record and payload.is_file():
                return
        self.writer.check(force=True)
        source = self.backend.payload(reference)
        if source != payload:
            with source.open("rb") as original, payload.open("wb") as destination:
                shutil.copyfileobj(original, destination, 8 * 1024**2)
        if payload.stat().st_size != reference["bytes"] or training.manifest_digest(payload) != reference["sha256"]:
            raise OSError("Completed epoch archive payload failed read-back.")
        manual.publish_record(path, record)
        self.emit("e01_epoch_archived", epoch=epoch, **reference)

    def save(self, state, *, improved=False):
        state = state | {"e01_operational_runtime": self.active_runtime, "e01_operational_gpu": self.gpu,
                         "e01_migration": self.migration, "e01_operations_sha256": self.settings.get("companion_sha256")}
        reference = super().save(state, improved=improved)
        if reference["role"] == "epoch":
            self.archive_receipt(reference, state["completed_epoch"])
        self.migration = None
        return reference


class ProductionAttempt(launch.ManualAttempt):
    def __init__(self, remote, log, budget, writer, settings, gpu):
        super().__init__(remote, log, budget)
        self.writer, self.settings, self.gpu = writer, settings, gpu

    @contextmanager
    def checkpoints(self, directory, identity, execution):
        control = self.run / "manual"
        yield ProductionCheckpoints(directory, control / "checkpoints", self.run / "epoch_archive",
                                    identity, self.emit, self.writer, self.settings, self.gpu, execution)

    def finish(self, result, output):
        self.writer.check(force=True)
        super().finish(result, output)


def scientific(project, settings, row, started, http):
    import e01_full_training as full

    writer = DriveWriter(http, NOTEBOOK_IDS[settings["architecture"]])
    writer.probe()
    info = launch.environment(gpu=True, strict=True)
    gpu = runtime_gpu(info, settings["target_gpu"])
    if gpu != settings["approved_gpu"]:
        raise PermissionError(f"Benchmark approval is for {settings['approved_gpu']}, assigned {gpu}.")
    budget = launch.ManualBudget(settings["budget"], row["run_id"], started)
    root, work = Path(settings["persistent_output_root"]), Path(settings["local_work_root"])
    cache_root = Path(settings["local_cache_root"])
    manual.check_mount(root)
    for directory in (work, cache_root):
        directory = directory.resolve()
        if not directory.is_relative_to("/content") or directory == Path("/content") or directory.is_relative_to("/content/drive"):
            raise PermissionError("Run work and cache must use dedicated VM-local directories under /content.")
    run_id, slug = row["run_id"], settings["architecture"]
    attempt = uuid.uuid4().hex
    run, execution = root / "runs" / run_id, row["full_execution"]
    control = run / "manual"
    base = {"run_id": run_id, "architecture": slug, "attempt": attempt, "runtime": launch.runtime_id(),
            "worker": f"pid-{os.getpid()}"}
    roles, _ = cache.frozen_roles(project)
    if budget.pause():
        raise PermissionError("The attempt CU allowance is at its pause reserve.")
    cache.verify_prepared_cache(cache_root, roles, cache.mask_hashes(project, roles),
                                lambda event, **fields: print(event, fields, flush=True))
    if budget.pause():
        raise PermissionError("Cache verification exhausted the attempt allowance.")
    with training.run_lock(Path("/content/irstd-e01-writer-locks") / run_id):
        new = execution["mode"] == "initial"
        if new and run.exists():
            raise FileExistsError("The E01 run already exists. Use required continuation.")
        if not new and not (control / "checkpoints/full_run.json").is_file():
            raise PermissionError("A verified initial scientific lineage is required for continuation.")
        frozen_runtime = ({} if new else manual.read_record(control / "checkpoints/full_run.json")["identity"]["runtime"])
        torch.set_float32_matmul_precision(frozen_runtime.get("float32_matmul_precision", "highest"))
        torch.backends.cudnn.allow_tf32 = frozen_runtime.get("cudnn_allow_tf32", False)
        if not new and (control / "terminal.json").is_file() and not execution.get("finalize_only"):
            if manual.read_record(control / "terminal.json")["status"] in {"Completed", "Ended"}:
                raise PermissionError("The scientific run has a committed terminal status.")
        pointer = control / "last_attempt.json"
        previous = manual.read_record(pointer) if pointer.is_file() else None
        writer.claim(base, settings.get("manual_resume"), previous, new=new)
        try:
            if new:
                run.mkdir(exist_ok=False)
                control.mkdir()
                (run / "attempts").mkdir()
            local, remote = work / "attempts" / run_id / attempt, run / "attempts" / attempt
            local.mkdir(parents=True, exist_ok=False)
            remote.mkdir(exist_ok=False)
            receipt = base | {"started_at": datetime.now(timezone.utc).isoformat(), "approval": execution["approval"],
                              "budget": budget.plan, "handoff": settings.get("manual_resume")}
            manual.publish_record(remote / "manual_attempt.json", receipt)
            manual.publish_record(pointer, receipt)
            manual.publish_record(remote / "runtime.json", info | {
                "gpu_type": gpu, "package": settings["package_sha256"], "companion": settings["companion_sha256"]})
            manual.publish_record(remote / "authorization.json", execution | {"migration": settings.get("migration")})
            with launch.AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
                managed = ProductionAttempt(remote, log, budget, writer, settings, gpu)
                managed.emit("e01_writer_claimed", attempt_id=attempt, gpu=gpu, **budget.telemetry())
                paths = {"project_root": project, "manifest": project / cache.PARENT, "full_dataset_root": cache_root,
                         "output_root": local / "output", "checkpoint_root": local / "checkpoint"}
                try:
                    return full.run_worker(row, paths, {"environment": row["environment"]},
                                           project / "notebooks" / launch.NOTEBOOKS[slug], slug, attempt, managed=managed)
                except BaseException:
                    managed.emit("worker_exception", traceback=traceback.format_exc())
                    raise
        finally:
            writer.release()
            print("e01_writer_released", attempt, flush=True)


def inspect_resume(settings):
    run_id = launch.RUN_IDS[settings["architecture"]]
    run = Path(settings["persistent_output_root"]) / "runs" / run_id
    mounted = run / "manual/checkpoints"
    owner = manual.read_record(mounted / "full_run.json")
    target = settings["target_gpu"]
    if target == "auto" and torch.cuda.is_available():
        target = runtime_gpu(launch.environment(gpu=True, strict=True))
    with TemporaryDirectory(prefix="e01-inspect-") as directory:
        store = manual.MountedCheckpoints(directory, mounted, owner["identity"],
                                         lambda event, **fields: print(event, fields, flush=True))
        store.backend = ArchiveGenerations(mounted, run / "epoch_archive", None)
        state = store.open(new=False)
        source = state.get("e01_operational_gpu") or gpu_from_fingerprint(owner["identity"]["runtime"])
        token = migration_token(run_id, source, target, store.source) if target in GPU_TYPES and source != target else None
        return {"run_id": run_id, "gpu": source, "target_gpu": target, "checkpoint": store.source,
                "completed_epoch": state["completed_epoch"], "next_sample": state["cursor"]["samples"],
                "previous_attempt": manual.read_record(run / "manual/last_attempt.json")["attempt"],
                "migration_token": token}


def main(request):
    project = Path(request["project"])
    manifest, settings = request["manifest"], request["settings"]
    mode = settings["mode"]
    if mode == "inspect_gpu":
        info = launch.environment(gpu=True, strict=True)
        return info | {"gpu_type": runtime_gpu(info, settings["target_gpu"])}
    if mode == "inspect_resume":
        launch.package_tree(project, manifest)
        return inspect_resume(settings)
    if mode not in launch.SCIENTIFIC and mode != "verify_fence":
        return launch.dispatch(project, manifest, settings)
    row = approved_row(settings) if mode in launch.SCIENTIFIC else None
    launch.package_tree(project, manifest)
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
        if mode == "verify_fence":
            writer = DriveWriter(http, NOTEBOOK_IDS[settings["architecture"]])
            writer.probe()
            _, _, values = writer.read()
            return {"marker": "E01 DRIVE FENCE VERIFIED", "writer": values.get(WRITER_KEY), "head": values.get(HEAD_KEY)}
        return scientific(project, settings, row, request["started"], http)


if __name__ == "__main__":
    import sys

    print(json.dumps(main(json.load(sys.stdin)), indent=2, default=str), flush=True)
