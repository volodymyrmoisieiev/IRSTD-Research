"""Mode selection, numerical readiness, logging and budget for independent E01 workers."""

import importlib.metadata
import json
import math
import os
import platform
import queue
import shutil
import socket
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import e01_colab_data as cache
import e01_colab_manual as manual
import e01_full_protocol as protocol
import training_state as training
from e01_colab_package import digest
from e01_colab_registry import PostgresRows, Registry
from e01_colab_remote import DriveBlobs, LeaseGuard, RemoteCheckpoints, RemoteGenerations


RUN_IDS = {"unet": "full-e01-unet-base32-s2026", "dnanet": "full-e01-dnanet-reference-ds-s2026",
           "segformer": "full-e01-segformer-mit-b0-s2026"}
NOTEBOOKS = {"unet": "05_UNet.ipynb", "dnanet": "06_DNANet.ipynb", "segformer": "07_SegFormer.ipynb"}
EVIDENCE = ("cuda", "linux_loader", "cache", "drive", "fencing", "replacement_vm", "concurrent_runs",
            "budget", "benchmark", "precision", "authorization")
MANUAL_EVIDENCE = tuple("manual_handoff" if gate == "fencing" else gate for gate in EVIDENCE)
MODES = ("inspect_environment", "verify_package", "prepare_cache", "synthetic_preflight",
         "manual_integration", "remote_integration", "launch_initial", "continue_authorized", "finalize_safe")
SCIENTIFIC = {"launch_initial", "continue_authorized", "finalize_safe"}


def coordination(settings):
    mode = settings.get("coordination", "manual")
    if mode not in {"manual", "postgres"}:
        raise ValueError("Select coordination='manual' or coordination='postgres'.")
    return mode


def package_tree(project, manifest):
    project = Path(project)
    for name, entry in manifest["files"].items():
        path = project / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Installed package integrity check failed: {name}")


def environment(*, gpu=False, strict=False):
    import torch

    details = {"python": platform.python_version(), "torch": str(torch.__version__), "system": platform.system(),
               "cuda_build": torch.version.cuda, "unrar": bool(shutil.which("unrar"))}
    packages = ("numpy", "pandas", "pillow", "opencv-python-headless", "matplotlib", "tqdm", "ipython",
                "psycopg", "google-auth", "requests")
    details["versions"] = {}
    for name in packages:
        try:
            details["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            details["versions"][name] = None
    version = tuple(map(int, str(torch.__version__).split("+")[0].split(".")[:2]))
    compatibility = ((3, 11) <= sys.version_info[:2] <= (3, 13) and (2, 9) <= version < (3, 0))
    details["compatible_api_candidate"] = compatibility
    if strict and (not compatibility or platform.system() != "Linux"):
        raise RuntimeError("Colab acceptance requires Linux, Python 3.11–3.13 and PyTorch 2.9–2.x.")
    if gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA GPU in this runtime.")
        gpu_name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        capability = torch.cuda.get_device_capability(0)
        if capability < (7, 5):
            raise RuntimeError("The candidate GPU must support compute capability 7.5 or greater.")
        details.update(gpu=gpu_name, capability=capability, free_vram_bytes=free, total_vram_bytes=total,
                       driver=training.cuda_driver_version(), cudnn=torch.backends.cudnn.version())
    return details


def approved_row(settings):
    mode, slug = settings["mode"], settings["architecture"]
    expected = RUN_IDS[slug]
    if settings["run_id"] != expected:
        raise PermissionError("Each primary architecture uses its registered E01 run ID.")
    if settings.get("authorize_training") is not True:
        raise PermissionError("Scientific modes require explicit run-bound authorization.")
    record = settings.get("execution") or {}
    gates = record.get("readiness") or {}
    required = MANUAL_EVIDENCE if coordination(settings) == "manual" else EVIDENCE
    missing = [gate for gate in required if not isinstance(gates.get(gate), str) or not gates[gate].strip()]
    if missing:
        raise PermissionError(f"Record approved cloud readiness evidence for: {', '.join(missing)}.")
    if record.get("package_sha256") != settings["package_sha256"]:
        raise PermissionError("Launch approval must bind the verified package checksum.")
    execution = dict(record, mode="initial" if mode == "launch_initial" else "continue",
                     finalize_only=mode == "finalize_safe")
    resume = "new" if mode == "launch_initial" else "required"
    if settings.get("resume_policy") != resume:
        raise PermissionError(f"Select explicit resume_policy={resume!r} for this mode.")
    if not settings.get("approved_gpu") or not settings.get("approved_validation_precision"):
        raise PermissionError("Record the approved GPU and validation precision from the benchmark.")
    if settings["approved_validation_precision"] not in {"fp16", "fp32"}:
        raise ValueError("The validation forward precision must be fp16 or fp32.")
    execution["validation_amp"] = settings["approved_validation_precision"] == "fp16"
    execution["checkpoint_interval_seconds"] = settings["checkpoint_interval_seconds"]
    execution["pause_after_epoch"] = settings["pause_after_epoch"]
    row = {"environment": settings.get("environment", "Colab"), "stage": "Full", "experiment": "E01",
           "run_id": expected, "authorize_training": True, "full_authorization": settings.get("full_authorization"),
           "resume": resume, "seed": protocol.POLICY["seed"], "preprocessing": "IR", "full_execution": execution,
           "physical_batch_size": settings["physical_batch_size"], "accumulation_steps": settings["accumulation_steps"],
           "max_epochs": settings["max_epochs"]}
    if row["max_epochs"] is None:
        raise PermissionError("Supply the approved scientific epoch budget explicitly.")
    protocol.effective_config(row, slug)
    return row


class Budget:
    def __init__(self, plan, run_id, started, *, clock=time.monotonic):
        slate = plan["slate"]
        allocations = slate["allocations_millicu"]
        integers = [slate["total_millicu"], slate["reserve_millicu"], plan["attempt_millicu"], *allocations.values()]
        labels = [slate["revision"], slate["approval"], plan["rate_evidence"]]
        if (set(allocations) != set(RUN_IDS.values())
                or any(type(i) is not int or i < 0 for i in integers)
                or any(not isinstance(label, str) or not label.strip() for label in labels)
                or not 0 < slate["reserve_millicu"] < slate["total_millicu"]
                or sum(allocations.values()) + slate["reserve_millicu"] > slate["total_millicu"]
                or not 0 < plan["attempt_millicu"] <= allocations[run_id]
                or (slate["previous_revision"] is not None
                    and (not isinstance(slate["previous_revision"], str) or not slate["previous_revision"].strip()
                         or not isinstance(slate["reconciliation"], str) or not slate["reconciliation"].strip()))):
            raise ValueError("The shared slate or attempt allocation exceeds its approved envelope.")
        self.configure_timer(plan, started, clock)

    def configure_timer(self, plan, started, clock):
        rate, buffer = plan["cu_per_hour"], plan["pause_reserve_seconds"]
        if (plan["rate_source"] not in {"user_entered", "measured_isolated"}
                or any(type(value) not in {float, int} or not math.isfinite(value) or value <= 0
                       for value in (rate, buffer))):
            raise ValueError("A positive CU rate, evidence source and pause reserve are required.")
        self.limit = plan["attempt_millicu"] * 3.6 / rate
        if self.limit <= buffer:
            raise ValueError("The attempt allowance does not cover the safe pause reserve.")
        self.plan, self.rate, self.buffer, self.clock, self.started = plan, rate, buffer, clock, started

    def telemetry(self):
        elapsed = max(0, self.clock() - self.started)
        return {"elapsed_runtime_s": round(elapsed, 2), "estimated_cu": elapsed * self.rate / 3600,
                "estimated_remaining_cu": max(0, self.limit - elapsed) * self.rate / 3600,
                "cu_rate": self.rate, "cu_rate_source": self.plan["rate_source"]}

    def pause(self):
        if self.clock() - self.started >= self.limit - self.buffer:
            return "compute_unit_estimate_reached_safety_reserve"
        return None


class ManualBudget(Budget):
    def __init__(self, plan, run_id, started, *, clock=time.monotonic):
        if not isinstance(plan, dict) or plan.get("run_id") != run_id:
            raise PermissionError("Manually approve a budget for this run ID.")
        approved, remaining, attempt = (plan.get(key) for key in (
            "approved_run_millicu", "remaining_run_millicu", "attempt_millicu"))
        if (any(type(value) is not int for value in (approved, remaining, attempt))
                or not 0 < attempt <= remaining <= approved
                or any(not isinstance(plan.get(key), str) or not plan[key].strip()
                       for key in ("approval", "rate_evidence", "balance_evidence"))):
            raise ValueError("Record the approved run budget, observed balance and bounded attempt allowance.")
        self.configure_timer(plan, started, clock)


class AttemptLog:
    def __init__(self, local, remote, base):
        self.local, self.remote, self.base = local, remote, base
        self.started = time.monotonic()
        self.entries = queue.Queue(maxsize=1024)
        self.failure = None
        self.thread = threading.Thread(target=self._mirror, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def _mirror(self):
        try:
            with self.remote.open("x", encoding="utf-8") as output:
                while (line := self.entries.get()) is not None:
                    output.write(line + "\n")
                    output.flush()
        except Exception as error:
            self.failure = error
            print(f"Persistent attempt log unavailable ({type(error).__name__}); VM-local log continues.", flush=True)

    def __exit__(self, *_):
        try:
            self.entries.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            print("Persistent attempt log flush unconfirmed. VM-local log remains available.", flush=True)

    def emit(self, event, **fields):
        item = {"event": event, **self.base, "elapsed_s": round(time.monotonic() - self.started, 3), **fields}
        line = json.dumps(item, allow_nan=False, separators=(",", ":"))
        with self.local.open("a", encoding="utf-8") as output:
            output.write(line + "\n")
        if not self.failure:
            try:
                self.entries.put_nowait(line)
            except queue.Full:
                self.failure = OSError("Persistent logging queue exceeded capacity.")
                print(str(self.failure), flush=True)
        visible = {key: value for key, value in fields.items()
                   if key not in {"objects", "readiness", "authorization_record", "runtime_metadata"}}
        print(f"{self.base['run_id']} · {item['elapsed_s']:.0f}s · {event} "
              + " · ".join(f"{key}={value}" for key, value in visible.items() if value is not None), flush=True)


class ManagedAttempt:
    def __init__(self, settings, registry, blobs, local, remote, log, budget, *, attempt, runtime, worker):
        self.settings, self.registry, self.blobs, self.local, self.remote = settings, registry, blobs, local, remote
        self.emit, self.budget = log.emit, budget
        self.attempt, self.runtime, self.worker = attempt, runtime, worker
        self.guard = None

    @contextmanager
    def checkpoints(self, directory, identity, execution):
        owner = self.registry.acquire(
            identity={"checkpoint_identity_sha256": protocol.fingerprint(identity), "drive_folder": self.blobs.folder,
                      "package_sha256": self.settings["package_sha256"]},
            runtime=self.runtime, worker=self.worker, attempt=self.attempt, mode=execution["mode"],
            takeover=self.settings.get("takeover"), approval=execution["approval"], budget=self.budget.plan,
        )
        self.emit("ownership_acquired", ownership_generation=owner["generation"], lease_s=self.registry.lease_seconds)
        with LeaseGuard(self.registry, self.emit) as guard:
            self.guard = guard
            backend = RemoteGenerations(directory, self.registry, self.blobs, self.emit)
            yield RemoteCheckpoints(directory, identity, self.emit, backend=backend, check_owner=guard.check)

    def pause_request(self):
        self.guard.check()
        pause = self.budget.pause()
        return requested_pause(self.remote.parent.parent) or pause

    def finish(self, result, output):
        for name in ("history.json", "history.csv", "full_status.json"):
            if (output / name).is_file():
                shutil.copyfile(output / name, self.remote / name)
        self.registry.mark_status(result)
        self.emit("remote_status_committed", status=result["status"], reason=result["reason"],
                  sequence=result["checkpoint"]["sequence"], **self.budget.telemetry())


def requested_pause(run):
    request = run / "pause.request.json"
    try:
        reason = json.loads(request.read_text(encoding="utf-8"))["reason"]
    except FileNotFoundError:
        return None
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A pause request must include a reason.")
    return reason


class ManualAttempt:
    def __init__(self, remote, log, budget):
        self.remote, self.emit, self.budget = remote, log.emit, budget
        self.run = remote.parent.parent
        self.next_pause_poll = 0
        self.operator_pause = None

    @contextmanager
    def checkpoints(self, directory, identity, execution):
        yield manual.MountedCheckpoints(directory, self.run / "manual" / "checkpoints", identity, self.emit)

    def pause_request(self):
        pause = self.budget.pause()
        now = time.monotonic()
        if not pause and now >= self.next_pause_poll:
            self.operator_pause = requested_pause(self.run)
            self.next_pause_poll = now + 15
        return pause or self.operator_pause

    def finish(self, result, output):
        for name in ("history.json", "history.csv", "full_status.json"):
            source = output / name
            if source.is_file():
                destination = self.remote / name
                shutil.copyfile(source, destination)
                if digest(destination) != digest(source):
                    raise OSError(f"Mounted Drive status read-back differs: {name}")
        terminal = self.run / "manual" / "terminal.json"
        if result["status"] in {"Completed", "Ended"} and not terminal.exists():
            manual.publish_record(terminal, {"status": result["status"], "checkpoint": result["checkpoint"]})
        self.emit("mounted_status_verified", status=result["status"], reason=result["reason"],
                  sequence=result["checkpoint"]["sequence"], **self.budget.telemetry())


def credentials(dsn, drive_auth_json=None):
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.credentials import Credentials

    if not dsn:
        raise PermissionError("Provide E01_POSTGRES_DSN via runtime secrets.")
    scopes = ["https://www.googleapis.com/auth/drive"]
    if drive_auth_json:
        google_credentials = Credentials.from_authorized_user_info(json.loads(drive_auth_json), scopes=scopes)
    else:
        google_credentials, _ = google.auth.default(scopes=scopes)
    return PostgresRows(dsn), AuthorizedSession(google_credentials)


def runtime_id():
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not boot_id:
        raise RuntimeError("Could not identify this runtime's boot ID.")
    return f"{socket.gethostname()}-{boot_id}"


@contextmanager
def attempt_manager(settings, execution, base, budget, dsn, drive_auth_json):
    run_id, attempt = base["run_id"], base["attempt"]
    work = Path(settings["local_work_root"])
    run = Path(settings["persistent_output_root"]) / "runs" / run_id
    if coordination(settings) == "manual":
        with manual.attempt_paths(work, run, base, new=execution["mode"] == "initial",
                                  confirmation=settings.get("manual_resume"), approval=execution["approval"],
                                  budget=budget.plan, finalize_only=execution.get("finalize_only", False)) as paths:
            local, remote = paths
            with AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
                yield local, remote, ManualAttempt(remote, log, budget)
        return
    if (run / "manual").exists():
        raise PermissionError("This run ID is already assigned to manual coordination.")
    local, remote = work / "attempts" / run_id / attempt, run / "attempts" / attempt
    local.mkdir(parents=True, exist_ok=False)
    remote.mkdir(exist_ok=False)
    rows, session = credentials(dsn, drive_auth_json)
    try:
        registry = Registry(rows, "full", run_id)
        blobs = DriveBlobs(session, settings["drive_generations_folder_id"], protocol.fingerprint(registry.key))
        blobs.check_folder(("generations", run_id, "runs", "E01", "IRSTD-Full", "IRSTD-Research"))
        if not (run / "generations").is_dir():
            raise ValueError("Create the documented run generation folder in Drive first.")
        with AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
            yield local, remote, ManagedAttempt(settings, registry, blobs, local, remote, log, budget,
                                               attempt=attempt, runtime=base["runtime"], worker=base["worker"])
    finally:
        session.close()


def scientific(project, settings, row, dsn, started, drive_auth_json):
    import e01_full_training as full

    runtime_info = environment(gpu=True, strict=True)
    if runtime_info["gpu"] != settings["approved_gpu"]:
        raise PermissionError("Current GPU does not equal the approved benchmark device name.")
    run_id, slug = row["run_id"], settings["architecture"]
    budget_type = ManualBudget if coordination(settings) == "manual" else Budget
    budget = budget_type(settings["budget"], run_id, started)
    if budget.pause():
        raise PermissionError("This VM has already reached the attempt pause reserve.")
    roles, _ = cache.frozen_roles(project)
    cache_root = Path(settings["local_cache_root"])
    cache.verify_prepared_cache(cache_root, roles, cache.mask_hashes(project, roles),
                                lambda event, **fields: print(event, fields, flush=True))
    if budget.pause():
        raise PermissionError("Cache verification exhausted the attempt's runtime allowance.")
    worker, attempt = f"pid-{os.getpid()}-{uuid.uuid4().hex}", uuid.uuid4().hex
    base = {"run_id": run_id, "architecture": slug, "attempt": attempt, "runtime": runtime_id(), "worker": worker}
    with attempt_manager(settings, row["full_execution"], base, budget, dsn, drive_auth_json) as paths:
        local, remote, managed = paths
        runtime_record = {**base, **runtime_info, "package_sha256": settings["package_sha256"],
                          "coordination": coordination(settings)}
        for name, record in (("runtime.json", runtime_record), ("authorization.json", row["full_execution"])):
            training.write_json(local / name, record)
            write_remote = manual.publish_record if coordination(settings) == "manual" else training.write_json
            write_remote(remote / name, record)
        managed.emit("runtime_ready", gpu=runtime_info["gpu"], free_vram_bytes=runtime_info["free_vram_bytes"],
                     **budget.telemetry())
        try:
            paths = {"project_root": project, "manifest": project / cache.PARENT, "full_dataset_root": cache_root,
                     "output_root": local / "output", "checkpoint_root": local / "checkpoint"}
            return full.run_worker(row, paths, {"environment": row["environment"]},
                                   project / "notebooks" / NOTEBOOKS[slug], slug, attempt, managed=managed)
        except BaseException:
            managed.emit("worker_exception", traceback=traceback.format_exc())
            raise


def dispatch(project, manifest, settings, *, dsn=None, started=None, drive_auth_json=None):
    project = Path(project)
    mode = settings["mode"]
    if mode not in MODES:
        raise ValueError(f"Unknown launcher mode: {mode}. Available: {MODES}")
    if mode == "inspect_environment":
        return environment()
    row = approved_row(settings) if mode in SCIENTIFIC else None
    package_tree(project, manifest)
    if mode == "verify_package":
        return {"marker": "PACKAGE VERIFIED", "version": manifest["version"], "files": len(manifest["files"])}
    if mode in {"manual_integration", *SCIENTIFIC} and coordination(settings) == "manual":
        if settings.get("environment", "Colab") == "Colab":
            manual.check_mount(Path(settings["persistent_output_root"]))
    if mode in {"manual_integration", "remote_integration"}:
        expected = "manual" if mode == "manual_integration" else "postgres"
        if coordination(settings) != expected or settings.get("authorize_training") is not False:
            raise PermissionError(f"Select coordination={expected!r} and keep scientific authorization false.")
    if mode in {"prepare_cache", "manual_integration", *SCIENTIFIC} and settings.get("environment", "Colab") == "Colab":
        keys = ("local_work_root",) if mode == "manual_integration" else ("local_work_root", "local_cache_root")
        for key in keys:
            root = Path(settings[key]).resolve()
            if (not root.is_relative_to("/content") or root == Path("/content")
                    or root.is_relative_to("/content/drive")
                    or any(os.path.ismount(path) for path in (root, *root.parents)
                           if path not in {Path("/"), Path("/content")})):
                raise PermissionError("Use VM-local cache and staging directories under /content.")
    if mode == "prepare_cache":
        roles, checksums = cache.frozen_roles(project)
        result = cache.prepare_cache(Path(settings["drive_project"]) / cache.ARCHIVE, settings["local_cache_root"],
                                     roles, cache.mask_hashes(project, roles),
                                     lambda event, **fields: print(event, fields, flush=True),
                                     extraction_timeout_seconds=settings.get("extraction_timeout_seconds",
                                                                             cache.EXTRACTION_TIMEOUT_SECONDS))
        return {"marker": "ALLOWLIST CACHE VERIFIED", "roles": {k: len(v) for k, v in roles.items()},
                "manifest": checksums, **result}
    if mode in {"synthetic_preflight", "manual_integration", "remote_integration"}:
        import e01_colab_preflight

        if mode == "synthetic_preflight":
            return e01_colab_preflight.synthetic(project, use_cuda=settings.get("synthetic_cuda") is True)
        if mode == "manual_integration":
            return e01_colab_preflight.mounted(project, settings)
        return e01_colab_preflight.remote(project, settings, dsn, drive_auth_json)
    return scientific(project, settings, row, dsn, started if started is not None else time.monotonic(), drive_auth_json)
