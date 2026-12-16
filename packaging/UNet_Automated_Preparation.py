# Run first on the assigned NVIDIA T4 or L4. The L4 runs one bounded disposable acceptance check.
# Set only if archived T4 evidence is inapplicable and a focused T4 check was approved.
UNET_FOCUSED_APPROVAL = None  # {"approval": "...", "minutes": 10, "cu": 2, "cu_per_hour": 2}

import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


UNET_RUN = "full-e01-unet-base32-s2026"
UNET_FINAL_EPOCH = 12
UNET_REVIEW_POLICY = "uninterrupted_through_e12"
UNET_GPU_TYPES = ("t4", "l4")
UNET_L4_ACCEPTANCE_SECONDS = 180
UNET_RECOVERY_VERSION = "unet-g1-bf16-v1"
UNET_RECOVERY_SHA = "57154992bac471b0cf1cda4bad061357c86cd9429c1ace63b3055bcd925cf64b"
UNET_RECOVERY_MEMBER = UNET_RECOVERY_VERSION + ".py"
UNET_RECOVERY_PROOF = "diagnostics/unet-g1-bf16-v1-bd8cd80bbb/acceptance.json"
UNET_RECOVERY_PROOF_SHA = "c63f5dd33db00a5f215c3acb15e811925257617506faeea96e95a18a7005294b"
UNET_G1_ID = "f4fa94a702a44b37b48f473f67de5a9b"
UNET_G1_SHA = "fbe29598dbd96903499d274c115c9e69cc955b1d0352a57bf87a8f1641ab9032"
UNET_G2_ID = "6bd7dc018cb14409a6bd5c60d4543eb1"
UNET_G2_SHA = "d96c066577a5d2ff531bd4f453c2a7a199a92165f9495f18a0393c6db2ac25b1"
UNET_FENCE_VERSION = "unet-drive-fence-v1"
UNET_FENCE_MEMBER = "UNet_Drive_Fence_v1.py"
UNET_FENCE_SHA = "42c258306dd30890df404b4965d09b1c367784c4ddc6fdf3db7e89149cc1b27b"
UNET_RECONCILIATION_MEMBER = "UNet_Checkpoint_Reconciliation.py"
UNET_RECONCILIATION_SHA = "595dddf7494de1c858fdc2d4741f4738b22c1c8b3f9d280e44ab9c758d66b7f6"
UNET_MOUNT = Path("/content/drive")
UNET_DRIVE = UNET_MOUNT / "MyDrive/IRSTD-Research"
UNET_ROOT = UNET_DRIVE / "IRSTD-Full/E01"
UNET_WORK = Path("/content/irstd-e01-unet-production-v121")
UNET_CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")
UNET_REPORT = UNET_WORK / "readiness.json"
UNET_LEDGER = UNET_WORK / "campaign.json"
UNET_RECOVERY_RECEIPT = UNET_WORK / (UNET_RECOVERY_VERSION + "-acceptance.json")
UNET_FENCE_RECEIPT = UNET_ROOT / "diagnostics" / UNET_FENCE_VERSION / UNET_G2_ID / "acceptance-promoted.json"
PACKAGE = "irstd-e01-full-colab-v1.1.1.zip"
COMPANION = "e01-production-v1.2.1.zip"
PINS = {
    PACKAGE: "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a",
    COMPANION: "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb",
}
UNET_PROJECT = UNET_WORK / "packages" / PINS[PACKAGE]
UNET_COMPANION = UNET_WORK / "packages" / PINS[COMPANION]
UNET_MEMBERS = ("e01_colab_production.py", "drive_conditional.py")
BENCH_SESSION = "bench-e01-t4-03"
BENCH_SHA = "931b4e304c0a3738afeabd0bd84acaf36391277f256330930458ae102beb2a55"
BENCH_NOTEBOOK_ID = __import__("os").getenv("IRSTD_BENCH_NOTEBOOK_ID", "")
BENCH_NOTEBOOK_SHA = "b04d75eeee2d572a0b023a2d7296b0782a66f54c0e21aa3836652ec4085aba67"
SAMPLE_SHA = "732308ca4115f944c6f6cc51cf373f57807a4b65dc50977e31643ca9808a85d0"
ROLE_SHA = "410e0cb0074e2bb252734b13171c7e11f9b88c50c46e37103867524ae7ddb3ae"
PILOT_SHA = "40a2acb1ec2bf17dd17c4f35c66f9375362347470f714454c068a9b6cbb6352e"
REPLACEMENT = "synthetic-e01-v121-348743aa65a4480bb9fc474a63149ff9"
FENCE = {
    "receipt_sha256": "b799b7932501e906735d9e9ba1c016ae277110ecc75ce357a4a76a3f0334cec5",
    "transport_sha256": "d60ec10878a372868431e302faa00a3a27ee7374e106f3f3a5a58ead00a79dd7",
    "resource": "E01 notebook file",
    "native": "passed",
    "injected": "passed",
    "stale_patch_status": 412,
}
UNET_EXPECTED = {
    "variant": "base_32", "learning_rate": 0.001, "seed": 2026, "pos_weight": 1000,
    "initialization": "from_scratch", "effective_batch_size": 4,
}
UNET_ROLES = {"full_train": 27038, "full_epoch_selection": 3020}
SAFE_PAUSE_SECONDS = 1200
TIME_MARGIN = 0.15
UNET_SCHEMA = 4


def unet_now():
    return datetime.now(timezone.utc).isoformat()


def unet_require(condition, message):
    if not condition:
        raise RuntimeError(message)


def unet_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unet_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unet_write(path, value):
    with TemporaryDirectory(dir=path.parent) as scratch:
        pending = Path(scratch) / path.name
        pending.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)


def unet_boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def unet_stream(command, *, cwd=None, environment=None, request=None, timeout=None):
    # Merge stdout and stderr and forward notebook interrupts to the worker.
    with subprocess.Popen(
        command, cwd=cwd, env=environment, stdin=request, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        bufsize=1, start_new_session=os.name == "posix",
    ) as process:
        expired = threading.Event()

        def expire():
            if process.poll() is None:
                expired.set()
                process.kill()

        timer = threading.Timer(timeout, expire) if timeout is not None else None
        if timer:
            timer.start()
        last_line = ""
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.strip():
                    last_line = line.strip()
            returncode = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                for line in process.stdout:
                    print(line, end="", flush=True)
                process.wait()
            raise
        finally:
            if timer:
                timer.cancel()
                timer.join()
        if expired.is_set():
            raise TimeoutError(f"Focused check reached its authorized {timeout:.0f}s limit.")
        if returncode:
            raise subprocess.CalledProcessError(returncode, command, stderr=last_line)


def unet_stage():
    UNET_PROJECT.parent.mkdir(parents=True, exist_ok=True)
    for archive in (PACKAGE, COMPANION):
        source = UNET_ROOT / "packages" / archive
        unet_require(source.is_file() and unet_sha(source) == PINS[archive], f"Missing or mismatched pinned ZIP: {source}")
    for archive, destination in ((PACKAGE, UNET_PROJECT), (COMPANION, UNET_COMPANION)):
        with ZipFile(UNET_ROOT / "packages" / archive) as bundle:
            if archive == PACKAGE:
                manifest = json.loads(bundle.read("PACKAGE_MANIFEST.json"))
                unet_require(manifest["version"] == "1.1.1", "Scientific package version differs.")
            else:
                unet_require(set(bundle.namelist()) == set(UNET_MEMBERS), "Unexpected companion ZIP members.")
            if not destination.exists():
                with TemporaryDirectory(dir=destination.parent) as scratch:
                    staged = Path(scratch) / "verified"
                    bundle.extractall(staged)
                    staged.rename(destination)
            if archive == COMPANION:
                for name in UNET_MEMBERS:
                    unet_require((destination / name).read_bytes() == bundle.read(name), f"Staged companion differs: {name}")
    for name, entry in manifest["files"].items():
        path = UNET_PROJECT / name
        unet_require(path.stat().st_size == entry["bytes"] and unet_sha(path) == entry["sha256"],
                     f"Staged scientific file differs: {name}")
    return manifest


def unet_dependencies():
    # Use the vetted benchmark's package versions for imports missing on this boot.
    modules = {"numpy": "numpy==2.4.6", "pandas": "pandas==2.2.3", "PIL": "pillow==11.3.0",
               "cv2": "opencv-python-headless==5.0.0.93", "matplotlib": "matplotlib==3.10.0",
               "tqdm": "tqdm==4.67.3", "IPython": "ipython==7.34.0",
               "google.auth": "google-auth==2.49.0", "requests": "requests==2.32.4"}
    install = [pin for module, pin in modules.items() if importlib.util.find_spec(module) is None]
    if install:
        unet_stream([sys.executable, "-m", "pip", "install", "--no-deps", *install])
    if not UNET_CACHE.is_dir() and not shutil.which("unrar"):
        unet_stream(["apt-get", "-qq", "update"])
        unet_stream(["apt-get", "-qq", "install", "-y", "unrar"])


# Keep project imports and CUDA out of the notebook kernel.
UNET_WORKER = r"""
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import google.auth
import numpy as np
import torch
from PIL import Image
from google.auth.transport.requests import AuthorizedSession

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_protocol as protocol
import e01_full_training as full
import pilot_data
import training_state as training
from UNet_Drive_Fence_v1 import committed_reference

request = json.load(sys.stdin)
action = request["action"]
project = Path(request["project"])
settings = request["settings"]
root, work = (Path(settings[key]) for key in ("persistent_output_root", "local_work_root"))
run_id = settings["run_id"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def emit(event, **fields):
    print(event, fields, flush=True)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def session():
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return AuthorizedSession(credentials, max_refresh_attempts=0)


def inspect_runtime():
    info = launch.environment(gpu=True, strict=True)
    gpu = production.runtime_gpu(info)
    require(gpu in request["gpu_types"], "Use a dedicated NVIDIA T4 or L4 runtime.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", torch.cuda.current_device())
    fingerprint = full.runtime_fingerprint({"environment": "Managed"}, device) | {
        "numpy": np.__version__, "opencv": cv2.__version__, "pillow": Image.__version__,
        "torch_config": torch.__config__.show(),
    }
    fields = {key: info[key] for key in ("python", "torch", "cuda_build", "driver", "cudnn", "gpu",
                                        "capability", "total_vram_bytes", "free_vram_bytes")}
    fields.update(opencv=cv2.__version__, opencv_threads=cv2.getNumThreads(), numpy=np.__version__,
                  logical_cpus=os.cpu_count(), host_memory_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                  cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  runtime_id=launch.runtime_id(), gpu_type=gpu, checkpoint_runtime=fingerprint)
    return fields


def checkpoint(run, head):
    match = re.fullmatch(r"([1-9][0-9]*):([0-9a-f]{32}):([0-9a-f]{32})", head or "")
    require(match, f"{run.name} has no valid canonical scientific checkpoint watermark.")
    owner_id = match[3]
    mounted = run / "manual/checkpoints"
    owner = manual.read_record(mounted / "full_run.json")
    identity = owner["identity"]
    config = identity["config"]
    require(owner["uuid"] == owner_id and owner["identity_sha256"] == protocol.fingerprint(identity)
            and config["run_id"] == run.name and config["stage"] == "Full" and config["experiment"] == "E01"
            and config["model"] == "unet", f"{run.name} checkpoint identity differs.")
    with TemporaryDirectory(dir=work) as staging:
        store = manual.MountedCheckpoints(staging, mounted, identity, emit)
        store.owner = owner
        store.backend = production.ArchiveGenerations(mounted, run / "epoch_archive", None)
        ref = committed_reference(store.read_records(), head, owner_id)
        state = store.load(ref)
    operational = state.get("e01_operational_runtime", identity["runtime"])
    gpu = production.gpu_from_fingerprint(operational)
    require(gpu in request["gpu_types"] and state.get("e01_operational_gpu", gpu) == gpu,
            "The committed U-Net checkpoint GPU fingerprint differs.")
    return {"checkpoint": ref, "owner": owner_id, "completed_epoch": state["completed_epoch"],
            "epoch": state["epoch"], "samples": state["cursor"]["samples"],
            "optimizer_step": state["global_optimizer_step"], "max_epochs": config["max_epochs"],
            "benchmark_review": config["benchmark_review"], "precision_review": config["precision_review"],
            "validation_amp": config["validation_amp"], "source_gpu": gpu, "source_runtime": operational,
            "identity_sha256": owner["identity_sha256"], "recovery": state.get("unet_recovery")}


def observe_writer(http, *, full_check):
    require(launch.RUN_IDS["unet"] == run_id, "Registered U-Net run differs.")
    file_id = production.NOTEBOOK_IDS["unet"]
    writer = production.DriveWriter(http, file_id)
    run = root / "runs" / run_id
    require(run.parent.is_dir(), "The registered E01 runs directory is unavailable.")
    head_key, owner_key = production.HEAD_KEY, production.WRITER_KEY
    for retry in range(3):
        _, _, values = writer.read()
        observed = {"file_id": file_id, "run_id": run_id, "path": str(run),
                    "writer": values.get(owner_key), "head": values.get(head_key)}
        if not os.path.lexists(run):
            require(owner_key not in values and head_key not in values, "U-Net path is absent but its canonical writer or watermark exists.")
            return observed | {"state": "fresh"}
        if not full_check:
            require(observed["writer"] is not None and str(observed["writer"]).endswith(":released"),
                    "U-Net writer is held or missing. Observe release before configuring this lineage.")
            return observed | {"state": "existing"}
        try:
            attempt = manual.read_record(run / "manual/last_attempt.json")
            holder, _, status = (observed["writer"] or "").partition(":")
            require(attempt["run_id"] == run_id and attempt["architecture"] == "unet"
                    and re.fullmatch(r"[0-9a-f]{32}", attempt["attempt"])
                    and holder == attempt["attempt"] and status == "released",
                    "U-Net canonical writer and attempt receipt disagree.")
            runtime = manual.read_record(run / "attempts" / attempt["attempt"] / "runtime.json")
            require(runtime["package"] == settings["package_sha256"] and runtime["companion"] == settings["companion_sha256"],
                    "U-Net attempt package or companion differs.")
            require(runtime["gpu_type"] in request["gpu_types"], "The prior U-Net attempt used an unsupported GPU.")
            verified = checkpoint(run, observed["head"])
            exports = run / "attempts" / attempt["attempt"] / "full_status.json"
            status_export = json.loads(exports.read_text()) if exports.is_file() else None
            _, _, refreshed = writer.read()
            require(refreshed.get(owner_key) == observed["writer"] and refreshed.get(head_key) == observed["head"],
                    "The U-Net writer or watermark changed during read-back.")
            return observed | {"state": "released", "budget": attempt["budget"],
                               "operator_pause_present": (run / "pause.request.json").exists(),
                               "status_export": status_export, "verified": verified, "attempt": attempt["attempt"],
                               "runtime": attempt["runtime"], "gpu": runtime["gpu_type"]}
        except (OSError, KeyError, ValueError, RuntimeError):
            if retry == 2:
                raise
            time.sleep(2)


def read_shared():
    path = root / "integration" / request["replacement"] / "acceptance.json"
    accepted = manual.read_record(path)
    seed = manual.read_record(path.with_name("seed.json"))
    restored, advanced = accepted["restored"], accepted["committed"]
    handoff = accepted["handoff"]
    require(accepted["run_id"] == seed["run_id"] == request["replacement"]
            and accepted["marker"] == "PRODUCTION V1.2.1 REPLACEMENT VM ACCEPTANCE PASS"
            and seed["marker"] == "PRODUCTION V1.2.1 CPU SEED VERIFIED"
            and accepted["pins"] == seed["pins"] == request["pins"]
            and accepted["boot_id"] != seed["boot_id"]
            and accepted["drive_file_id"] == seed["drive_file_id"]
            and handoff["previous_runtime_stopped"] is True and handoff["previous_attempt"] == seed["attempt"]
            and bool(handoff["evidence"].strip()) and accepted["former_writer"] == seed["writer"]
            and accepted["takeover_without_evidence_rejected"] is True
            and accepted["stale_owner_publication_rejected"] is True and accepted["stale_drive_patch_http_status"] == 412
            and restored == seed["committed"] and restored["position"]["samples"] == 8
            and advanced["position"]["samples"] == 12 and advanced["position"]["optimizer_step"] == 3
            and advanced["checkpoint"]["sequence"] == restored["checkpoint"]["sequence"] + 1
            and accepted["writer_after_release"] == f"{accepted['attempt']}:released"
            and accepted["scientific_optimizer_updates"] == seed["scientific_optimizer_updates"] == 0,
            "Replacement-VM receipt does not prove the pinned, fenced exact-cursor recovery.")
    require(digest(Path(production.__file__).with_name("drive_conditional.py")) == request["fence"]["transport_sha256"],
            "Live fence acceptance applies to a different Drive transport.")
    return {"replacement_vm": {"file": str(path), "sha256": digest(path), "observed_utc": accepted["observed_utc"],
                               "restored": restored["checkpoint"], "advanced": advanced["checkpoint"]},
            "drive": request["fence"]}


def focused():
    with session() as http:
        response = http.get(f"https://www.googleapis.com/drive/v3/files/{request['benchmark_notebook_id']}",
                            params={"alt": "media"}, timeout=20, allow_redirects=False)
        require(response.status_code == 200 and hashlib.sha256(response.content).hexdigest() == request["benchmark_notebook_sha"],
                "The published E01 benchmark notebook is missing or differs from the vetted source.")
        notebook = response.json()
    definitions = {"__name__": "unet_focused"}
    for cell in (1, 3, 5, 7, 9, 11, 15):
        source = "".join(notebook["cells"][cell]["source"])
        exec(compile(source, f"E01 benchmark cell {cell}", "exec"), definitions)
    bench_root = root / "benchmarks"
    definitions.update(DEADLINE=request["deadline"], WORK=work, ROOT=root, BENCH_ROOT=bench_root,
                       CACHE=Path(settings["local_cache_root"]), MODELS=("unet",), BATCHES=(1,))
    guard = definitions["guard"]
    guard()
    roles, hashes = cache.frozen_roles(project)
    require(hashes["ordered_roles_sha256"] == request["role_sha"], "Focused benchmark roles differ.")
    cache_dir = definitions["CACHE"]
    masks = json.loads(cache.receipt_path(cache_dir).read_text())["mask_sha256"]
    panels = definitions["read_samples"](bench_root / "inputs" / definitions["SAMPLE_FILE"], roles)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    kernels, model_name, sample_name, code = full.notebook_kernels(project / "notebooks/05_UNet.ipynb", "unet")
    make_sample = definitions["set_sample_loader"](kernels, sample_name, cache_dir, protocol, training, pilot_data, masks)
    config = definitions["model_config"](protocol, "unet", 1)
    model, initial = definitions["make_model"](kernels, model_name, protocol, training, "unet", device)
    free, total = torch.cuda.mem_get_info(device)
    result = {"scientific_optimizer_updates": 0, "scope": "unet:1x4", "kernel_hashes": code}
    kind = request["kind"]
    if kind in {"throughput", "l4_acceptance"}:
        optimizer, scheduler, scaler = kernels["create_optimizer"](model, config)
        measured = {}
        names = ("stress_largest", "warm_mixed", "train_720", "train_934", "train_992", "short_tail")
        if kind == "l4_acceptance":
            names = tuple(name for name in names if name != "warm_mixed")
            require(production.runtime_gpu(launch.environment(gpu=True, strict=True)) == "l4"
                    and request["checkpoint_overhead"] is not None, "L4 acceptance needs the L4 and archived checkpoint timing.")
        for name in names:
            guard()
            emit("focused_train_panel", panel=name)
            records = panels[name][:8] if kind == "l4_acceptance" else panels[name]
            if name == "warm_mixed":
                del optimizer, scheduler, scaler, model
                definitions["clean_cuda"]()
                model, timed_initial = definitions["make_model"](kernels, model_name, protocol, training, "unet", device)
                require(timed_initial == initial, "Timed initialization differs from the U-Net stress screen.")
                optimizer, scheduler, scaler = kernels["create_optimizer"](model, config)
            if name == "warm_mixed" and request["checkpoint_overhead"] is None:
                with TemporaryDirectory(prefix="bench-unet-focused-", dir=bench_root / "results") as output:
                    measured[name], checkpoint_timing = definitions["checkpoint_probe"](
                        manual, full, protocol, training, model, optimizer, scheduler, scaler, device, config, kernels,
                        make_sample, records, work, Path(output), initial, panel_event=emit)
            else:
                measured[name], _ = definitions["train_panel"](
                    full, protocol, training, model, optimizer, scheduler, scaler, device, config,
                    kernels, make_sample, records, work, emit)
            definitions["check_memory"](measured[name], free, total, name)
        result["train"] = measured
        result["checkpoint_seconds"] = (request["checkpoint_overhead"] if request["checkpoint_overhead"] is not None
                                        else checkpoint_timing["populated"]["total_s"])
        del optimizer, scheduler, scaler
    name, expected_sha, epoch = definitions["PILOT"]["unet"]
    require(expected_sha == request["pilot_sha"], "Focused Pilot provenance differs.")
    with TemporaryDirectory(dir=work) as local:
        path = Path(local) / name
        shutil.copyfile(bench_root / "inputs/pilot" / name, path)
        require(digest(path) == expected_sha, "Focused Pilot checkpoint SHA-256 differs.")
        weights = training.load_checkpoint(path)
        require(weights["completed_epoch"] == epoch, "Focused Pilot checkpoint epoch differs.")
        model.load_state_dict(weights["model"], strict=True)
    del weights
    definitions["clean_cuda"]()
    grid = tuple(protocol.SELECTION["thresholds"])
    guard()
    if kind == "precision":
        emit("focused_precision", precision="fp32_vs_fp16", thresholds=len(grid))
        ref, ref_maps = definitions["validate"](kernels, config, model, device, full, make_sample, panels, grid, False, audit=True)
        guard()
        try:
            amp, amp_maps = definitions["validate"](kernels, config, model, device, full, make_sample, panels, grid, True, audit=True)
            result["audit"] = definitions["audit_precision"](ref_maps, amp_maps, grid, ref["summary"], amp["summary"])
        except (FloatingPointError, ValueError, torch.OutOfMemoryError) as error:
            result["audit"] = {"amp_failure": str(error), "recommended_precision": "fp32_no_tf32"}
        result["validation_precision"] = "fp32"
    else:
        observations = []
        for _ in range(1 if kind == "l4_acceptance" else 2):
            guard()
            emit("focused_validation", precision="fp32", thresholds=len(grid))
            val, _ = definitions["validate"](kernels, config, model, device, full, make_sample, panels, grid, False)
            require(free - val["val_peak_reserved_bytes"] >= max(1024**3, 0.10 * total), "Focused validation VRAM headroom is too small.")
            observations.append(val)
        population = {"role_width_counts": {role: dict(Counter(str(row["image_width"]) for row in records))
                                           for role, records in roles.items()}, "checkpoint_interval_s": 900}
        metrics = definitions["estimate_epoch"](population, {"validation": {"25": observations},
                              "checkpoint": {"populated": {"total_s": result["checkpoint_seconds"]}}}, result["train"])
        result.update(projection=metrics, validation=observations)
        if kind == "l4_acceptance":
            require(torch.get_float32_matmul_precision() == "highest" and not torch.backends.cudnn.allow_tf32
                    and not torch.backends.cuda.matmul.allow_tf32 and observations[0]["amp"] is False,
                    "L4 validation must use FP32 without TF32.")
            result.update(validation_precision="fp32", tf32=False)
    guard()
    return result


manual.check_mount(root)
if action in {"runtime", "prepare_cache", "focused"}:
    launch.package_tree(project, request["manifest"])
if action == "runtime":
    data = inspect_runtime()
    # These are verified against the signed E01 policy, which owns the full recipe.
    model = protocol.POLICY["models"]["unet"]
    data["registered"] = {"variant": model["variant"], "learning_rate": model["learning_rate"],
                          "pos_weight": protocol.POLICY["loss"]["pos_weight"], "seed": protocol.POLICY["seed"],
                          "initialization": protocol.POLICY["initialization"],
                          "effective_batch_size": protocol.POLICY["baseline"]["effective_batch_size"]}
    roles, data["manifest"] = cache.frozen_roles(project)
    data["roles"] = {key: len(value) for key, value in roles.items()}
elif action == "prepare_cache":
    data = production.main({"project": str(project), "manifest": request["manifest"],
                            "settings": settings | {"mode": action}})
    data["cache_receipt_sha256"] = digest(cache.receipt_path(Path(settings["local_cache_root"])))
elif action == "writer":
    with session() as http:
        data = observe_writer(http, full_check=request["full_check"])
elif action == "shared":
    data = read_shared()
elif action == "focused":
    data = focused()
else:
    raise ValueError(f"Unknown read-only preparation action: {action}")
Path(request["output"]).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
"""


def unet_environment(extra, companion_path=UNET_COMPANION):
    return os.environ | {
        "PYTHONPATH": os.pathsep.join((str(companion_path), str(UNET_PROJECT / "notebooks"))),
        "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        **extra,
    }


def unet_stage_worker(directory, name, sha):
    staged = Path(directory) / name
    staged.write_bytes((UNET_ROOT / "packages" / name).read_bytes())
    unet_require(unet_sha(staged) == sha, f"The staged U-Net worker differs: {name}.")
    return staged


def unet_fence_evidence():
    proof = unet_read(UNET_FENCE_RECEIPT)
    digest = proof.pop("record_sha256", None)
    signed = hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    recovery = proof.get("reconciliation") or {}
    target = recovery.get("checkpoint") or {}
    tests = proof.get("tests", {})
    restore = tests.get("interrupted_journal_and_exact_restore", {})
    unet_require(digest == signed and proof.get("status") == recovery.get("status") == "PASS"
                 and proof.get("version") == UNET_FENCE_VERSION and proof.get("module_sha256") == UNET_FENCE_SHA
                 and proof.get("scientific_optimizer_updates") == recovery.get("scientific_optimizer_updates") == 0
                 and recovery.get("run_id") == UNET_RUN and target.get("id") == UNET_G2_ID
                 and target.get("sha256") == UNET_G2_SHA and recovery.get("parent", {}).get("id") == UNET_G1_ID
                 and recovery.get("parent", {}).get("sha256") == UNET_G1_SHA
                 and recovery.get("samples") == restore.get("samples") == 4604
                 and recovery.get("optimizer_step") == restore.get("optimizer_step") == 1151
                 and restore.get("scientific_optimizer_updates") == 0 and "L4" in str(restore.get("gpu"))
                 and proof.get("canonical_after") == [recovery.get("canonical_writer"), recovery.get("canonical_head")]
                 and isinstance(recovery.get("canonical_head"), str)
                 and recovery["canonical_head"].startswith(f"2:{UNET_G2_ID}:")
                 and recovery.get("canonical_writer") == f"{recovery.get('failed_attempt')}:released"
                 and tests.get("unrelated_metadata") == [412, 200] and tests.get("competing_writer") == [412]
                 and tests.get("changed_parent") == [412] and tests.get("repeated_412_and_release") == [412] * 4 + [200]
                 and tests.get("injected_500_503") == [500, 503, 200] and tests.get("ambiguous_success") == [200]
                 and bool(tests.get("normal_and_idempotent")),
                 "G2 live acceptance, exact L4 restore or canonical promotion could not be verified.")
    return {"version": UNET_FENCE_VERSION, "worker_sha256": UNET_FENCE_SHA,
            "receipt_sha256": unet_sha(UNET_FENCE_RECEIPT), "generation": UNET_G2_ID}


def unet_reconcile_g2(*, gpu):
    with TemporaryDirectory(dir=UNET_WORK) as directory:
        unet_stage_worker(directory, UNET_FENCE_MEMBER, UNET_FENCE_SHA)
        runner = unet_stage_worker(directory, UNET_RECONCILIATION_MEMBER, UNET_RECONCILIATION_SHA)
        command = [sys.executable, "-u", str(runner), "--promote"]
        if gpu:
            command.append("--l4")
        unet_stream(command, cwd=UNET_WORK, environment=unet_environment({}), timeout=600)


def unet_worker(action, *, timeout=None, **fields):
    request = {
        "action": action, "project": str(UNET_PROJECT), "pins": PINS, "fence": FENCE, "gpu_types": UNET_GPU_TYPES,
        "replacement": REPLACEMENT, "benchmark_notebook_id": BENCH_NOTEBOOK_ID, "benchmark_notebook_sha": BENCH_NOTEBOOK_SHA,
        "role_sha": ROLE_SHA, "pilot_sha": PILOT_SHA, "manifest": unet_read(UNET_PROJECT / "PACKAGE_MANIFEST.json"),
        "settings": {"coordination": "manual", "architecture": "unet", "run_id": UNET_RUN,
                     "target_gpu": "auto", "authorize_training": False, "package_sha256": PINS[PACKAGE],
                     "companion_sha256": PINS[COMPANION], "drive_project": str(UNET_DRIVE),
                     "persistent_output_root": str(UNET_ROOT), "local_work_root": str(UNET_WORK),
                     "local_cache_root": str(UNET_CACHE)}, **fields,
    }
    with TemporaryDirectory(dir=UNET_WORK) as scratch:
        input_path, output = Path(scratch) / "request.json", Path(scratch) / "result.json"
        script = Path(scratch) / "prepare_worker.py"
        script.write_text(UNET_WORKER, encoding="utf-8")
        unet_stage_worker(scratch, UNET_FENCE_MEMBER, UNET_FENCE_SHA)
        unet_write(input_path, request | {"output": str(output)})
        with input_path.open("rb") as stream:
            unet_stream([sys.executable, "-u", str(script)], cwd=UNET_WORK,
                        environment=unet_environment({}), request=stream, timeout=timeout)
        return unet_read(output)


def unet_archive(runtime):
    path = UNET_ROOT / "benchmarks/results" / BENCH_SESSION / "benchmark.json"
    if not path.is_file() or unet_sha(path) != BENCH_SHA:
        return None, ["missing or mismatched archived benchmark SHA-256"]
    archive = unet_read(path)
    model = archive["models"]["unet"]
    batch = model["batches"]["1"]
    unet_require(
        archive["session"] == BENCH_SESSION and archive["status"] == "matrix_complete"
        and archive["package_sha256"] == PINS[PACKAGE] and archive["sample_sha256"] == SAMPLE_SHA
        and archive["manifest"] == runtime["manifest"] and archive["scientific_optimizer_updates"] == 0
        and archive["train_precision"] == "fp16_amp" and archive["checkpoint_interval_s"] == 900
        and model["variant"] == "base_32" and (batch["physical_batch_size"], batch["accumulation_steps"]) == (1, 4)
        and batch["status"] == "feasible" and not batch["amp_overflow_events"]
        and model["validation_status"] == "pass" and model["pilot_audit"]["sha256"] == PILOT_SHA
        and model["precision"]["recommended_precision"] == "fp32_no_tf32",
        "Pinned historical evidence does not cover the registered U-Net and its frozen roles.",
    )
    saved = archive["runtime"]
    expected = {key: archive["gpu_info"][key] for key in
                ("python", "torch", "cuda_build", "driver", "cudnn", "gpu", "capability", "total_vram_bytes")}
    expected.update({key: saved[key] for key in (
        "opencv", "opencv_threads", "numpy", "cublas_workspace_config", "cudnn_benchmark",
        "cudnn_deterministic", "deterministic_algorithms", "threads", "interop_threads",
    )})
    numerical_mismatch = [key for key, value in expected.items() if runtime.get(key) != value]
    return archive, numerical_mismatch


def unet_budget_bound(approval):
    unet_require(isinstance(approval, dict) and isinstance(approval.get("approval"), str)
                 and approval["approval"].strip(),
                 "Focused T4 checks are needed. Set UNET_FOCUSED_APPROVAL with approved minutes, CU and the observed T4 CU/hour.")
    values = [approval.get(key) for key in ("minutes", "cu", "cu_per_hour")]
    unet_require(all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values),
                 "Focused approval values must be finite and positive.")
    minutes, cu, rate = values
    unet_require(minutes <= 30 and cu <= 15, "Focused allowance exceeds the E01 benchmark limits of 30 minutes or 15 CU.")
    return min(minutes * 60, cu * 3600 / rate)


def unet_projection(metrics):
    base = metrics["train_epoch_s"] + metrics["checkpoint_epoch_s"]
    return {"nominal_epoch_seconds": base + metrics["validation_epoch_s"],
            "high_epoch_seconds": base + metrics["validation_epoch_max_s"]}


def unet_l4_evidence(report):
    steps = report["steps"]
    runtime = steps["runtime"]
    archive, _ = unet_archive(runtime)
    unet_require(archive is not None, "L4 acceptance needs the pinned T4 benchmark for precision and checkpoint overhead.")
    previous = steps.get("benchmark", {})
    path = UNET_WORK / "l4-acceptance.json"
    receipt_binding = {"readiness": report["binding"], "runtime_signature": report["runtime_signature"],
                       "archive_sha256": BENCH_SHA, "benchmark_notebook_sha256": BENCH_NOTEBOOK_SHA}
    result = unet_read(path) if path.is_file() and (not previous or unet_sha(path) == previous["sha256"]) else {}
    if result.get("binding") == receipt_binding:
        print("Reusing this boot's L4 acceptance measurement.", flush=True)
    else:
        overhead = archive["models"]["unet"]["checkpoint"]["populated"]["total_s"]
        print(f"Running one disposable L4 acceptance check, capped at {UNET_L4_ACCEPTANCE_SECONDS}s.", flush=True)
        result = unet_worker("focused", timeout=UNET_L4_ACCEPTANCE_SECONDS, kind="l4_acceptance",
                             deadline=time.monotonic() + UNET_L4_ACCEPTANCE_SECONDS, checkpoint_overhead=overhead)
        result |= {"observed_utc": unet_now(), "binding": receipt_binding}
        unet_write(path, result)
    peak = max(*(row["train_peak_reserved_bytes"] for row in result["train"].values()),
               result["validation"][0]["val_peak_reserved_bytes"])
    unet_require(runtime["free_vram_bytes"] - peak >= max(1024**3, 0.10 * runtime["total_vram_bytes"]),
                 "Current L4 memory cannot cover the measured stress peak plus headroom.")
    unet_require(result["scientific_optimizer_updates"] == 0 and result["scope"] == "unet:1x4"
                 and result["validation_precision"] == "fp32" and result["tf32"] is False,
                 "L4 acceptance did not verify the registered U-Net precision and scope.")
    projection = unet_projection(result["projection"])
    unet_require(all(math.isfinite(value) and value > 0 for value in projection.values()),
                 "L4 acceptance did not produce a usable throughput projection.")
    evidence = {"source": str(path), "sha256": unet_sha(path), "reused": False, "gpu_type": "l4",
                "scientific_optimizer_updates": 0}
    steps["benchmark"] = evidence | projection
    steps["precision"] = evidence | {"validation_precision": "fp32", "tf32": False,
                                    "archived_precision_sha256": BENCH_SHA}
    print(f"L4 acceptance passed | Train {result['projection']['weighted_train_fps']:.2f} frames/s | "
          f"FP32 validation {result['validation'][0]['val_images_per_second']:.2f} frames/s | "
          f"checkpoint-inclusive projection {projection['high_epoch_seconds'] / 3600:.3f} h/epoch.", flush=True)


def unet_evidence(report, approval):
    runtime = report["steps"]["runtime"]
    if runtime["gpu_type"] == "l4":
        unet_l4_evidence(report)
        return
    archive, numerical_mismatch = unet_archive(runtime)
    bench_mismatch = list(numerical_mismatch)
    if archive is not None:
        model = archive["models"]["unet"]
        batch = model["batches"]["1"]
        peak = max(*(panel["train_peak_reserved_bytes"] for panel in (batch["stress_largest"], *batch["train"].values())),
                   *(panel["val_peak_reserved_bytes"] for panel in model["validation"]["25"]))
        if runtime["free_vram_bytes"] - peak < max(1024**3, 0.10 * runtime["total_vram_bytes"]):
            raise RuntimeError("Current T4 free memory cannot cover the archived U-Net stress peak plus headroom.")
        for key in ("logical_cpus", "host_memory_bytes"):
            if runtime[key] < archive["runtime"][key]:
                bench_mismatch.append(key)
    cached = report["steps"]
    if not bench_mismatch:
        print("Reusing archived U-Net T4 throughput and checkpoint projection.", flush=True)
        cached["benchmark"] = {
            "source": BENCH_SESSION, "sha256": BENCH_SHA, "reused": True, "gpu_type": "t4",
            "nominal_epoch_seconds": 3190.436363360371, "high_epoch_seconds": 3195.615858821818,
            "scientific_optimizer_updates": 0,
        }
    if not numerical_mismatch:
        print("Reusing the archived U-Net precision audit. Validation uses FP32 with TF32 disabled.", flush=True)
        cached["precision"] = {"source": BENCH_SESSION, "sha256": BENCH_SHA, "reused": True, "gpu_type": "t4",
                               "validation_precision": "fp32", "tf32": False,
                               "audit": {"object_counts_changed": True, "max_abs_probability_delta": 0.11275231838226318}}
    needed = []
    for gate, reason in (("precision", numerical_mismatch), ("benchmark", bench_mismatch)):
        if not reason:
            continue
        previous = cached.get(gate)
        if previous and not previous["reused"]:
            path = Path(previous["source"])
            if path.is_file() and unet_sha(path) == previous["sha256"]:
                print(f"Reusing completed focused {gate} evidence.", flush=True)
                continue
        cached.pop(gate, None)
        needed.append((gate, reason))
    if not needed:
        return
    print(f"Focused checks needed: {needed}", flush=True)
    limit = unet_budget_bound(approval)
    booking = report.setdefault("focused_booking", {"approval": approval, "started_monotonic": time.monotonic()})
    if booking["approval"]["approval"] != approval["approval"]:
        # An explicitly different approval is a new bounded booking. Prior receipts survive.
        booking = report["focused_booking"] = {"approval": approval, "started_monotonic": time.monotonic()}
    unet_require(booking["approval"] == approval, "A changed focused allowance requires a new approval reference.")
    unet_write(UNET_REPORT, report)
    deadline = booking["started_monotonic"] + limit
    overhead = archive["models"]["unet"]["checkpoint"]["populated"]["total_s"] if archive is not None else None
    for gate, reason in needed:
        remaining = deadline - time.monotonic()
        unet_require(remaining > 0, "Focused preparation allowance is exhausted. Preserve receipts and obtain revised approval.")
        print(f"Running approved focused {gate} check, {remaining:.0f}s left.", flush=True)
        result = unet_worker("focused", timeout=remaining, kind="precision" if gate == "precision" else "throughput",
                             deadline=deadline, checkpoint_overhead=overhead)
        unet_require(result["scientific_optimizer_updates"] == 0 and result["scope"] == "unet:1x4",
                     "Focused benchmark result has an invalid scientific scope.")
        source = UNET_WORK / f"focused-{gate}.json"
        unet_write(source, result | {"observed_utc": unet_now(), "runtime": runtime, "approval": approval})
        evidence = {"source": str(source), "sha256": unet_sha(source), "reused": False, "gpu_type": "t4",
                    "replaced_fields": reason,
                    "scientific_optimizer_updates": 0}
        if gate == "precision":
            evidence.update(validation_precision="fp32", tf32=False, audit=result["audit"])
        else:
            evidence.update(unet_projection(result["projection"]))
        cached[gate] = evidence
        unet_write(UNET_REPORT, report)


def unet_recovery_evidence(report, writer):
    runtime = report["steps"]["runtime"]
    unet_require(runtime["gpu_type"] == "l4",
                 "T4 detection is available. Production recovery requires separate T4 numerical acceptance.")
    unet_require(writer["state"] == "released", "Recovery requires the released, committed U-Net lineage.")
    module = UNET_ROOT / "packages" / UNET_RECOVERY_MEMBER
    unet_require(module.is_file() and unet_sha(module) == UNET_RECOVERY_SHA,
                 "The versioned U-Net recovery module is missing or differs.")
    if not UNET_RECOVERY_RECEIPT.is_file() or unet_sha(UNET_RECOVERY_RECEIPT) != UNET_RECOVERY_PROOF_SHA:
        durable = UNET_ROOT / UNET_RECOVERY_PROOF
        unet_require(durable.is_file() and unet_sha(durable) == UNET_RECOVERY_PROOF_SHA,
                     "The pinned U-Net G1 recovery receipt is unavailable.")
        with TemporaryDirectory(dir=UNET_WORK) as directory:
            copy = Path(directory) / UNET_RECOVERY_RECEIPT.name
            copy.write_bytes(durable.read_bytes())
            unet_require(unet_sha(copy) == UNET_RECOVERY_PROOF_SHA, "The staged recovery receipt differs.")
            copy.replace(UNET_RECOVERY_RECEIPT)
    proof = unet_read(UNET_RECOVERY_RECEIPT)
    state = writer["verified"]
    source, accepted = proof.get("source") or {}, proof.get("acceptance") or {}
    unet_require(proof.get("status") == "PASS" and proof.get("version") == UNET_RECOVERY_VERSION
                 and proof.get("worker_sha256") == UNET_RECOVERY_SHA and proof.get("source_unchanged") is True
                 and proof.get("scientific_optimizer_updates") == 0
                 and 0 < proof.get("diagnostic_seconds", 0) <= 900 and 0 < proof.get("estimated_cu", 0) <= 0.75
                 and proof.get("runtime") == runtime["checkpoint_runtime"]
                 and proof.get("source_identity_sha256") == state["identity_sha256"]
                 and source.get("id") == UNET_G1_ID and source.get("sha256") == UNET_G1_SHA
                 and accepted.get("samples", 0) >= 5000 and accepted.get("overflows") == 0
                 and accepted.get("updates", 0) * 4 == accepted["samples"]
                 and accepted.get("widths") == [720, 934, 992]
                 and accepted.get("validation_precision") == "fp32_no_tf32",
                 "U-Net recovery acceptance does not match this runtime, package and scientific lineage.")
    first_transition = state["checkpoint"] == source
    prior = state.get("recovery") or {}
    unet_require(first_transition or (prior.get("version") == UNET_RECOVERY_VERSION
                 and prior.get("precision") == "bf16" and prior.get("source") == source
                 and prior.get("worker_sha256") == UNET_RECOVERY_SHA and prior.get("scaler_active") is False),
                 "The canonical checkpoint is neither the verified G1 nor its accepted BF16 continuation.")
    train_fps = accepted["train_fps"]
    archived_fps = unet_read(Path(report["steps"]["benchmark"]["source"]))["validation"][0]["val_images_per_second"]
    validation_fps = min(accepted["validation_fps"], archived_fps)
    checkpoint_seconds = max(4.4, max(accepted["checkpoint_seconds"]) + proof.get("drive_checkpoint_seconds", 0))
    unet_require(all(math.isfinite(value) and value > 0 for value in (train_fps, validation_fps, checkpoint_seconds))
                 and proof.get("drive_checkpoint_seconds", 0) > 0,
                 "Recovery requires measured Train, FP32 validation and Drive checkpoint timings.")
    return {"version": UNET_RECOVERY_VERSION, "precision": "bf16", "source": source,
            "worker_sha256": UNET_RECOVERY_SHA, "receipt_sha256": unet_sha(UNET_RECOVERY_RECEIPT),
            "train_fps": train_fps, "validation_fps": validation_fps, "checkpoint_seconds": checkpoint_seconds}


def unet_prepare():
    from google.colab import auth, drive

    unet_require(platform.system() == "Linux", "Use the existing U-Net notebook on a Linux Colab GPU runtime.")
    UNET_WORK.mkdir(parents=True, exist_ok=True)
    binding = {"schema": UNET_SCHEMA, "boot": unet_boot(), "run": UNET_RUN, "pins": PINS}
    report = unet_read(UNET_REPORT) if UNET_REPORT.is_file() else {}
    if report.get("binding") != binding:
        previous = report.get("binding", {})
        same_boot = all(previous.get(key) == binding[key] for key in ("boot", "run", "pins"))
        report = {"binding": binding, "steps": {},
                  "started_utc": report["started_utc"] if same_boot else unet_now(),
                  "started_monotonic": report["started_monotonic"] if same_boot else time.monotonic()}
    report.update(status="preparing", blocker=None, updated_utc=unet_now())
    unet_write(UNET_REPORT, report)
    steps = report["steps"]
    steps.pop("recovery", None)
    steps.pop("publication", None)
    stage = "assigned GPU"
    try:
        visible = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True, check=True, timeout=15).stdout.splitlines()
        hardware = re.match(r"GPU 0: (?:(?:NVIDIA|Tesla) )?(T4|L4)\b", visible[0]) if len(visible) == 1 else None
        unet_require(hardware, f"Expected one NVIDIA T4 or L4 before mounting Drive. Detected: {visible}")
        print(f"Preparing {UNET_RUN} on {visible[0].split(' (')[0]}.", flush=True)
        stage = "Drive mount and package verification"
        if not os.path.ismount(UNET_MOUNT):
            drive.mount(str(UNET_MOUNT))
        unet_require(UNET_ROOT.is_dir(), f"Mounted E01 project is absent: {UNET_ROOT}.")
        unet_stage()
        auth.authenticate_user()
        unet_dependencies()
        stage = "registered experiment and actual runtime"
        runtime = unet_worker("runtime")
        unet_require(runtime["gpu_type"] == hardware[1].lower() and runtime["registered"] == UNET_EXPECTED and runtime["roles"] == UNET_ROLES
                     and runtime["manifest"]["ordered_roles_sha256"] == ROLE_SHA, "Registered U-Net recipe or permitted roles differ.")
        signature = {key: value for key, value in runtime.items() if key != "free_vram_bytes"}
        if report.get("runtime_signature") != signature:
            for gate in ("cache", "benchmark", "precision"):
                steps.pop(gate, None)
        report["runtime_signature"] = signature
        steps["runtime"] = runtime
        if runtime["gpu_type"] == "l4":
            stage = "U-Net G2 Drive reconciliation and exact L4 restore"
            if not UNET_FENCE_RECEIPT.is_file():
                print("Verifying G2 and rehearsing its publication on disposable Drive files. No training is started.",
                      flush=True)
                unet_reconcile_g2(gpu=True)
            steps["publication"] = unet_fence_evidence()
        stage = "U-Net canonical writer and registered run path"
        steps["writer"] = unet_worker("writer", full_check=False)
        unet_write(UNET_REPORT, report)
        if runtime["gpu_type"] == "t4" and UNET_FOCUSED_APPROVAL is None:
            stage = "benchmark and validation precision applicability"
            unet_evidence(report, None)
            unet_write(UNET_REPORT, report)
        stage = "existing Drive fence and replacement-VM acceptance"
        if "shared" not in steps:
            steps["shared"] = unet_worker("shared")
        print("Reusing accepted Drive fence and replacement-VM checks.", flush=True)
        unet_write(UNET_REPORT, report)
        stage = "U-Net canonical writer and checkpoint read-back"
        steps["writer"] = unet_worker("writer", full_check=True)
        unet_write(UNET_REPORT, report)
        unet_require(runtime["gpu_type"] == "l4",
                     "T4 detection passed. A separate T4 numerical acceptance is required before training.")
        stage = "VM-local allowlist dataset integrity"
        receipt = UNET_CACHE.with_name(UNET_CACHE.name + ".verified.json")
        if (not UNET_CACHE.is_dir() or not receipt.is_file()
                or steps.get("cache", {}).get("cache_receipt_sha256") != unet_sha(receipt)):
            steps.pop("cache", None)
            steps["cache"] = unet_worker("prepare_cache")
        else:
            print("Reusing this boot's verified allowlist receipt. Production rechecks all assets before training.", flush=True)
        unet_require(steps["cache"]["marker"] == "ALLOWLIST CACHE VERIFIED"
                     and steps["cache"]["roles"] == UNET_ROLES and steps["cache"]["manifest"] == runtime["manifest"],
                     "Allowlist verification did not prove the two authorized roles.")
        if runtime["gpu_type"] == "l4" or UNET_FOCUSED_APPROVAL is not None:
            stage = "GPU-specific acceptance and throughput"
            unet_evidence(report, UNET_FOCUSED_APPROVAL)
        stage = "U-Net numeric recovery acceptance"
        steps["recovery"] = unet_recovery_evidence(report, steps["writer"])
        report.update(status="ready", updated_utc=unet_now(),
                      preparation_seconds=round(time.monotonic() - report["started_monotonic"], 2),
                      scientific_optimizer_updates=0)
        unet_write(UNET_REPORT, report)
        print(f"U-Net readiness report: {UNET_REPORT}. Run the Configuration cell next.", flush=True)
    except BaseException as error:
        report.update(status="blocked", updated_utc=unet_now(),
                      blocker={"step": stage, "type": type(error).__name__,
                               "reason": getattr(error, "stderr", None) or str(error)})
        unet_write(UNET_REPORT, report)
        print(f"U-Net preparation blocked at {stage}. See earlier diagnostics and {UNET_REPORT}.", flush=True)
        raise


if __name__ == "__main__":
    UNET_ARMED = None
    unet_prepare()
