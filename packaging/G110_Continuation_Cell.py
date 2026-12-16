"""Colab recovery cell for the verified G110 stop. Set the observed balance in the calling cell."""

import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from google.colab import drive


ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
WORK = Path("/content/irstd-e01-dnanet-g18-universal")
RUN = "full-e01-dnanet-reference-ds-s2026"
SCI = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
OPS = "cc088420cace67e351dd8923f2807a1e3a8342fa8d81203504070b9f75324b0c"
PRIOR = "94e00b3adc134f54bb0ef8f859e4cd7d"
OLD_VM = "20390ba8c3dd-2de3e679-1397-49ed-935e-71ed871fdedf"
NEW_VM = "2344a525aff7-c23dc0a3-a37c-48f2-b788-c879515544d2"
G110 = dict(id="25e3e69584c24617b0c2c9bda13d0bbe", sequence=110, phase="train", role="step", bytes=57151441,
            sha256="c30716dfcfcdb46cc412ef3eef8ec831c7f9577955113acaf000e427287ef4f6")
TERMINATION = ("Colab listed only the replacement L4; the read-only kernel probe confirmed a different boot ID, "
               "no old PID, no active CUDA processes, the preceding writer still held, and the G110 watermark.")
RESERVE = 180
MAX_ATTEMPT_MILLICU = 15_000
SESSION_MINUTES_REMAINING = None
PAUSE_AFTER_EPOCH = 12


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signed_record(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return record | {"record_sha256": hashlib.sha256(raw).hexdigest()}


def read_record(path):
    content = json.loads(path.read_text(encoding="utf-8"))
    record = {key: value for key, value in content.items() if key != "record_sha256"}
    if signed_record(record) != content:
        raise RuntimeError(f"Record signature differs: {path.name}")
    return record


def verify_package(directory, manifest):
    for name, entry in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise RuntimeError(f"Package member differs: {name}")


def campaign_revision(prior_sha, prior_revision, spent, balance, evidence_id, evidence_sha):
    return dict(revision="g18-80cu-r4", g18_sha256=prior_revision["g18_sha256"],
                limit_millicu=prior_revision["limit_millicu"], prior_attempt=PRIOR,
                prior_attempt_sha256=prior_sha, checkpoint=G110, spent_millicu=spent,
                observed_balance_millicu=balance,
                reconciliation="Signed interrupted-attempt evidence and conservative Colab balance reconciliation.",
                interrupted_attempt_evidence={"id": evidence_id, "sha256": evidence_sha})


def resume_g110(balance_millicu, observed_at, rate, receipt_id):
    started = time.monotonic()
    start_utc = datetime.now(timezone.utc)
    vm = socket.gethostname() + "-" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if vm != NEW_VM or Path("/proc/151380").exists():
        raise RuntimeError("Recheck old VM termination and the current process state before recovery.")
    observed_at = datetime.fromisoformat(observed_at)
    if (type(balance_millicu) is not int or balance_millicu <= 0 or observed_at.tzinfo is None
            or observed_at > start_utc or not math.isfinite(rate) or rate <= 0):
        raise ValueError("Enter the current Colab Resources balance, timestamp and L4 rate.")
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
    packages = ROOT / "packages"
    scientific_zip = packages / "irstd-e01-full-colab-v1.1.1.zip"
    operations_zip = packages / "e01-dnanet-g18-universal-v1.3.3.zip"
    if (digest(scientific_zip), digest(operations_zip)) != (SCI, OPS):
        raise RuntimeError("Scientific or operational package SHA-256 differs.")

    branch = ROOT / "recovery_branches" / RUN / "g18-bf16-v1"
    pointer = branch / "manual" / "last_attempt.json"
    prior_sha = digest(pointer)
    previous = read_record(pointer)
    previous_budget = previous["budget"]
    prior_revision = previous_budget["campaign_revision"]
    if (previous["attempt"], previous["runtime"], prior_revision["limit_millicu"]) != (PRIOR, OLD_VM, 80000):
        raise RuntimeError("The signed predecessor or 80 CU campaign differs.")
    events = branch / "attempts" / PRIOR / "events.jsonl"
    events_sha = digest(events)
    baseline = prior_revision["observed_balance_millicu"]
    lines = events.read_text(encoding="utf-8").splitlines()
    first, last = json.loads(lines[0]), json.loads(lines[-1])
    elapsed = first["elapsed_runtime_s"] + last["elapsed_s"] - first["elapsed_s"]
    minimum_charge = math.ceil(elapsed * previous_budget["cu_per_hour"] / 3.6)
    if baseline - balance_millicu < minimum_charge:
        raise RuntimeError("The account debit is below the measured interrupted attempt. Refresh Colab Resources.")

    elapsed_before_start = (start_utc - observed_at).total_seconds()
    available_balance = balance_millicu - math.ceil(elapsed_before_start * rate / 3.6)
    spent = prior_revision["spent_millicu"] + baseline - available_balance
    allowance = min(prior_revision["limit_millicu"] - spent, available_balance)
    attempt_millicu = min(MAX_ATTEMPT_MILLICU, allowance)
    if attempt_millicu <= math.ceil(RESERVE * rate / 3.6):
        raise RuntimeError("The reconciled account cannot cover the pause reserve.")

    project = WORK / "packages" / SCI
    project.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(scientific_zip) as bundle:
        manifest = json.loads(bundle.read("PACKAGE_MANIFEST.json"))
        verify_package(project, manifest)
    print("G110_PACKAGES_VERIFIED", OPS, flush=True)
    cutoff = None if SESSION_MINUTES_REMAINING is None else time.monotonic() + 60 * SESSION_MINUTES_REMAINING

    def run_worker(mode, *, receipt_id=None, approval=None):
        captured = {}
        with TemporaryDirectory(dir=WORK, prefix="g110-v133-") as temporary:
            scratch = Path(temporary)
            with ZipFile(operations_zip) as bundle:
                manifest = json.loads(bundle.read("PACKAGE_MANIFEST.json"))
                bundle.extractall(scratch)
            verify_package(scratch, manifest)
            stop = scratch / "safe-pause.request"
            payload = dict(mode=mode, fp32_approval=None, cu_per_hour=rate, receipt_id=receipt_id, approval=approval,
                           cap=PAUSE_AFTER_EPOCH, started=started, session_deadline=cutoff,
                           acceptance_deadline=None,
                           stop_file=str(stop), companion_sha256=OPS)
            spec = scratch / "request.json"
            spec.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
            worker = scratch / "DNANet_G18_Precision_Recovery.py"
            command = [sys.executable, "-u", str(worker), str(ROOT), str(project), str(WORK), str(scratch), str(spec)]
            env = os.environ | {"PYTHONPATH": str(project / "notebooks"), "PYTHONDONTWRITEBYTECODE": "1"}
            with subprocess.Popen(command, cwd=scratch, env=env, start_new_session=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", bufsize=1) as child:
                try:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        if mode == "forecast" and line.startswith("{"):
                            row = json.loads(line)
                            captured[row["event"]] = row
                except KeyboardInterrupt:
                    if mode == "continue":
                        stop.touch()
                        print("Safe pause requested. Wait for checkpoint and writer release.", flush=True)
                        for line in child.stdout:
                            print(line, end="", flush=True)
                    elif child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        raise
                if child.wait() != 0:
                    raise RuntimeError(f"DNANet {mode} exited with status {child.returncode}.")
        return captured

    cached = Path("/content/irstd-e01-cache/IRDST_real_train_only")
    if not cached.is_dir() or not cached.with_suffix(".verified.json").is_file():
        raise RuntimeError("Verified dataset cache is absent. Recheck the VM before starting preparation.")
    receipt_path = ROOT / "recovery_evidence" / RUN / "universal-v1" / vm / f"{receipt_id}.json"
    if len(receipt_id) != 32 or any(c not in "0123456789abcdef" for c in receipt_id):
        raise ValueError("Invalid receipt ID.")
    proof = read_record(receipt_path)
    if (proof["id"] != receipt_id or proof["runtime_id"] != vm or proof["release"] != OPS
            or proof["precision"] != "bf16" or proof["gpu"]["profile"] != "l4" or proof["cu_per_hour"] != rate):
        raise RuntimeError("The receipt belongs to a different release, VM, precision, GPU, or CU rate.")
    records = run_worker("forecast", receipt_id=receipt_id)
    head = records["continuation_head"]
    watermark = f"110:{G110['id']}:cee8f26097704a7bafcc93a0d82106a8"
    if (head["checkpoint"] != G110 or head["writer"] != f"{PRIOR}:held" or head["watermark"] != watermark
            or (head["completed_epoch"], head["epoch"], head["samples"]) != (10, 11, 25784)
            or proof["result"]["gpu"] != "NVIDIA L4"
            or proof["result"]["new_overflows"] != 0 or digest(pointer) != prior_sha or digest(events) != events_sha):
        raise RuntimeError("The expected G110, L4 BF16, predecessor journal or writer changed.")
    projection = next(row for row in records["remaining_time_and_cu"]["milestones"] if row["target"] == 12)
    needed = math.ceil(1150 * projection["estimated_cu"])
    prep_millicu = math.ceil((time.monotonic() - started) * rate / 3.6)
    print(f"G110_APPROVAL_BUDGET available={allowance} mCU attempt={attempt_millicu} mCU forecast_with_reserve={needed} mCU receipt={receipt_id}",
          flush=True)
    if attempt_millicu < needed + prep_millicu:
        raise RuntimeError("The reconciled allowance is below the projected cost to E12.")

    evidence_id = uuid4().hex
    base = dict(run_id=RUN, previous_attempt=PRIOR, previous_attempt_sha256=prior_sha, checkpoint=G110)
    balance_evidence = f"Colab Resources showed {balance_millicu / 1000:.3f} CU at {observed_at.isoformat()} and rate {rate} CU/h."
    audited = base | dict(id=evidence_id, previous_runtime=OLD_VM, current_runtime=vm, writer=head["writer"],
                          watermark=watermark, termination_evidence=TERMINATION, events_sha256=events_sha,
                          baseline_balance_millicu=baseline, balance_millicu=balance_millicu,
                          observed_at=observed_at.isoformat(), balance_evidence=balance_evidence)
    evidence_dir = branch / "manual" / "budget_reconciliations"
    evidence_dir.mkdir(exist_ok=True)
    evidence = evidence_dir / f"{evidence_id}.json"
    with evidence.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(signed_record(audited), allow_nan=False) + "\n")
    if read_record(evidence) != audited:
        raise RuntimeError("The reconciliation receipt failed read-back.")
    revision = campaign_revision(prior_sha, prior_revision, spent, available_balance, evidence_id, digest(evidence))
    approval_text = "Operator approved the G110 recovery and reconciliation to E12 on L4 BF16, under 80 CU from G18."
    budget = dict(run_id=RUN, approved_run_millicu=previous_budget["approved_run_millicu"],
                  remaining_run_millicu=allowance, attempt_millicu=attempt_millicu, pause_reserve_seconds=RESERVE,
                  cu_per_hour=rate, rate_source="user_entered", rate_evidence=balance_evidence,
                  balance_evidence=balance_evidence, approval=approval_text, campaign_revision=revision)
    token = f"{RUN}:l4:bf16:through:{PAUSE_AFTER_EPOCH}:{G110['id']}:{receipt_id}"
    CONTINUATION_APPROVAL = dict(token=token, evidence=approval_text,
        initial_reviewed=[3], budget=budget,
        handoff=dict(run_id=RUN, previous_attempt=PRIOR, previous_runtime_stopped=True, evidence=TERMINATION),
        intermediate_review=dict(mode="log_and_continue", reviewed_epoch=3,
            checkpoint_id="17c633d532344516838dd3ab24721351",
            checkpoint_sha256="90d1be15970919f5198652045845954e9f39edae70a59d401ae126fa3ec6b3ec", evidence=approval_text))
    run_worker("continue", receipt_id=receipt_id, approval=CONTINUATION_APPROVAL)
