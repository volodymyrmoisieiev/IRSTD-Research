# Validate on the existing A100, then explicitly select "continue" and enter approval.
DNANET_MODE = "validate"
DNANET_PRECISION = "bf16"
DNANET_E3_APPROVAL = None

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Timer
import time
from zipfile import ZipFile

from google.colab import auth

ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
WORK = Path("/content/irstd-e01-production-v1.2.0")
PACKAGE_SHA = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
COMPANION_SHA = "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb"
MAX_BF16_VALIDATION_SECONDS = 240
MAX_FP32_VALIDATION_SECONDS = 600


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_worker(command, cwd, env, timeout):
    expired = Event()
    last_line = ""
    with subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                          start_new_session=True, bufsize=1) as child:
        def stop():
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        def expire():
            expired.set()
            stop()

        timer = Timer(timeout, expire) if timeout is not None else None
        if timer:
            timer.start()
        finished = False
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                if line.strip():
                    last_line = line.strip()
            code = child.wait()
            finished = True
        except KeyboardInterrupt:
            # Let production run its writer-release finally block on an ordinary interrupt.
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                for line in child.stdout:
                    print(line, end="", flush=True)
            child.wait()
            finished = True
            raise
        finally:
            if timer:
                timer.cancel()
                timer.join()
            if not finished:
                stop()
    if expired.is_set():
        raise RuntimeError(f"DNANet {DNANET_MODE} reached its {timeout}s timeout. Last output: {last_line[:300]}")
    if code:
        raise RuntimeError(f"DNANet {DNANET_MODE} exited {code}. Last output: {last_line[:300]}")


if DNANET_MODE not in {"verify", "validate", "continue"} or DNANET_PRECISION not in {"bf16", "fp32"}:
    raise ValueError("Use verify, validate, or continue with bf16 or fp32.")
if DNANET_MODE == "continue" and not isinstance(DNANET_E3_APPROVAL, dict):
    raise PermissionError("A same-runtime validation receipt and explicit E3 approval are required.")
if not os.path.ismount("/content/drive") or not ROOT.is_dir():
    raise RuntimeError("Use the current A100 with the existing Drive mount.")
if "DNANET_G18_SOURCE" not in globals():
    raise RuntimeError("Run the G18 worker-definition cell first.")
compile(DNANET_G18_SOURCE, "dnanet_g18.py", "exec")
started = time.monotonic()
packages = ROOT / "packages"
scientific_zip = packages / "irstd-e01-full-colab-v1.1.1.zip"
companion_zip = packages / "e01-production-v1.2.1.zip"
if sha256(scientific_zip) != PACKAGE_SHA or sha256(companion_zip) != COMPANION_SHA:
    raise RuntimeError("Pinned E01 scientific ZIP or fenced companion differs.")
project = WORK / "packages" / PACKAGE_SHA
if not project.is_dir():
    project.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=project.parent) as directory, ZipFile(scientific_zip) as archive:
        staging = Path(directory) / "verified"
        archive.extractall(staging)
        staging.rename(project)
if DNANET_MODE == "continue":
    auth.authenticate_user()
with TemporaryDirectory(dir=WORK, prefix="g18-precision-") as directory:
    scratch = Path(directory)
    with ZipFile(companion_zip) as archive:
        for name in ("e01_colab_production.py", "drive_conditional.py"):
            (scratch / name).write_bytes(archive.read(name))
    worker = scratch / "dnanet_g18.py"
    worker.write_text(DNANET_G18_SOURCE, encoding="utf-8")
    request = scratch / "request.json"
    request.write_text(json.dumps({"mode": DNANET_MODE, "precision": DNANET_PRECISION,
                                   "approval": DNANET_E3_APPROVAL, "started": started,
                                   "companion_sha256": COMPANION_SHA}, allow_nan=False), encoding="utf-8")
    environment = os.environ | {"PYTHONPATH": str(project / "notebooks"), "PYTHONUNBUFFERED": "1",
                                "PYTHONDONTWRITEBYTECODE": "1"}
    limit = None
    if DNANET_MODE == "validate":
        limit = MAX_BF16_VALIDATION_SECONDS if DNANET_PRECISION == "bf16" else MAX_FP32_VALIDATION_SECONDS
    elif DNANET_MODE == "verify":
        limit = 90
    run_worker([sys.executable, "-u", str(worker), str(ROOT), str(project), str(WORK), str(scratch), str(request)],
               scratch, environment, limit)

