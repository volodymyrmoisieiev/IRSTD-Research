"""Single-operator E01 attempts and verified generations on the Colab Drive mount."""

import json
import os
import re
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import training_state as training
from e01_full_checkpoints import Checkpoints, LocalGenerations, valid_id
from e01_full_protocol import fingerprint


def read_record(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.pop("record_sha256", None) != fingerprint(record):
        raise ValueError(f"Manual record failed SHA-256 verification: {path.name}")
    return record


def publish_record(path, record):
    signed = record | {"record_sha256": fingerprint(record)}
    # The other checkpoint journal slot remains untouched if this write is interrupted.
    path.write_text(json.dumps(signed, allow_nan=False) + "\n", encoding="utf-8")
    if fingerprint(read_record(path)) != signed["record_sha256"]:
        raise OSError(f"Mounted Drive record read-back differs: {path.name}")


class MountedGenerations(LocalGenerations):
    def initialize(self):
        self.directory.mkdir()
        self.objects.mkdir()

    def persist(self, staged, reference):
        with staged.open("rb") as source, self.payload(reference).open("xb") as destination:
            shutil.copyfileobj(source, destination, 8 * 1024**2)

    def publish(self, record):
        content = {key: value for key, value in record.items() if key != "record_sha256"}
        publish_record(self.directory / f"commit-{record['sequence'] % 2}.json", content)

    def rotate(self, retained):
        for path in self.objects.glob("*.pt"):
            if valid_id(path.stem) and path.stem not in retained:
                path.unlink(missing_ok=True)


class MountedCheckpoints(Checkpoints):
    def __init__(self, local, mounted, identity, emit):
        super().__init__(local, identity, emit, backend=MountedGenerations(mounted))

    def open(self, *, new, verify_state=None):
        owner = self.backend.directory / "full_run.json"
        if new:
            super().open(new=True, verify_state=verify_state)
            publish_record(owner, self.owner)
            return None
        training.write_json(self.directory / owner.name, read_record(owner))
        return super().open(new=False, verify_state=verify_state)

    def load(self, reference, path=None):
        if path is not None:
            return super().load(reference, path)
        if shutil.disk_usage(self.directory).free < reference["bytes"] + 64 * 1024**2:
            raise OSError("Insufficient VM disk for mounted checkpoint read-back.")
        with TemporaryDirectory(prefix="readback-", dir=self.directory) as scratch:
            path = Path(scratch) / "verified.pt"
            shutil.copyfile(self.backend.payload(reference), path)
            state = super().load(reference, path)
        self.emit("mounted_readback_verified", generation=reference["id"], bytes=reference["bytes"])
        return state


def check_mount(root):
    mount = Path("/content/drive")
    if not os.path.ismount(mount) or not root.resolve().is_relative_to(mount / "MyDrive") or not root.is_dir():
        raise PermissionError("Mount the notebook's Google Drive and select the existing E01 root in MyDrive.")


def authorize_resume(run_id, runtime, previous, confirmation):
    if (previous.get("run_id") != run_id or not valid_id(previous.get("attempt"))
            or not isinstance(previous.get("runtime"), str) or not previous["runtime"].strip()):
        raise PermissionError("The preceding attempt could not be identified.")
    if previous["runtime"] == runtime:
        raise PermissionError("The previous VM is still this runtime. Stop it and start a replacement VM.")
    evidence = confirmation.get("evidence") if isinstance(confirmation, dict) else None
    if (not isinstance(evidence, str) or not evidence.strip()
            or confirmation.get("previous_runtime_stopped") is not True
            or confirmation.get("run_id") != run_id or confirmation.get("previous_attempt") != previous["attempt"]):
        raise PermissionError("Confirm previous VM termination for this run ID and preceding attempt explicitly.")


@contextmanager
def attempt_paths(work, run, base, *, new, confirmation, approval, budget, finalize_only=False):
    run_id, attempt = base["run_id"], base["attempt"]
    control = run / "manual"
    pointer = control / "last_attempt.json"
    with training.run_lock(work / "manual-locks" / run_id):
        if new:
            run.mkdir(exist_ok=False)
            control.mkdir()
            (run / "attempts").mkdir()
        else:
            try:
                previous = read_record(pointer)
            except FileNotFoundError as error:
                raise PermissionError("No verified preceding manual attempt exists for this run ID.") from error
            authorize_resume(run_id, base["runtime"], previous, confirmation)
            status = control / "terminal.json"
            try:
                read_record(status)
            except FileNotFoundError:
                pass
            else:
                if not finalize_only:
                    raise PermissionError("The manual run has a committed terminal status.")
        local, mounted = work / "attempts" / run_id / attempt, run / "attempts" / attempt
        local.mkdir(parents=True, exist_ok=False)
        mounted.mkdir(exist_ok=False)
        record = base | {"started_at": datetime.now(timezone.utc).isoformat(), "approval": approval,
                         "handoff": None if new else confirmation, "budget": budget}
        publish_record(mounted / "manual_attempt.json", record)
        publish_record(pointer, record)
        yield local, mounted


def integration_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"synthetic-[a-z0-9][a-z0-9-]{0,62}", value):
        raise PermissionError("Use a new disposable synthetic-* run ID.")
    return value
