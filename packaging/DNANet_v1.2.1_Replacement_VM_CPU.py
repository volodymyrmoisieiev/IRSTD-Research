# Paste this same cell into two separate CPU Colab notebooks. Leave the A100 tab alone.
# VM A: ACTION = "seed". VM B: ACTION = "recover", after VM A has been terminated.
ACTION = "seed"

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import google.auth
import torch
from google.auth.transport.requests import AuthorizedSession
from google.colab import auth, drive


ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
BASE = "irstd-e01-full-colab-v1.1.1.zip"
COMPANION = "e01-production-v1.2.1.zip"
PINS = {
    BASE: "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a",
    COMPANION: "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb",
}
PREFIX = "synthetic-e01-v121-"
FILES = "https://www.googleapis.com/drive/v2/files"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stage_fixture(work):
    require(not any(work.iterdir()), "The fixture requires an empty staging directory.")
    for name, expected in PINS.items():
        with (ROOT / "packages" / name).open("rb") as source:
            require(hashlib.file_digest(source, "sha256").hexdigest() == expected,
                    f"Package SHA-256 differs for {name}.")
            source.seek(0)
            with ZipFile(source) as bundle:
                if name == BASE:
                    manifest = json.loads(bundle.read("PACKAGE_MANIFEST.json"))
                    entries = bundle.namelist()
                    require(manifest["version"] == "1.1.1" and manifest["package"] == BASE
                            and len(entries) == len(set(entries))
                            and set(entries) == set(manifest["files"]) | {"PACKAGE_MANIFEST.json"},
                            "Scientific package version or contents differ.")
                    # Include all signed notebook dependencies and test sources, with data left in the archive.
                    members = [path for path in entries if path.startswith(("notebooks/", "tests/"))
                               or path in {"PACKAGE_MANIFEST.json", "EXPERIMENT_PROTOCOL.md"}]
                    bundle.extractall(work, members)
                    for path in members:
                        if path == "PACKAGE_MANIFEST.json":
                            continue
                        content = (work / path).read_bytes()
                        entry = manifest["files"][path]
                        require(len(content) == entry["bytes"] and hashlib.sha256(content).hexdigest() == entry["sha256"],
                                f"Staged scientific package file differs: {path}.")
                else:
                    members = ["e01_colab_production.py", "drive_conditional.py"]
                    require(sorted(bundle.namelist()) == sorted(members), "Companion package contents differ.")
                    bundle.extractall(work, members)


def check_fixture_file(transport, run_id, production):
    require(transport.file_id not in production.NOTEBOOK_IDS.values(), "Refusing a production notebook file ID.")
    response, _ = transport.read_response("read_replacement_fixture", transport.url,
                                          {"fields": "id,title,mimeType,labels(trashed)"})
    entry = response.json()
    require((entry["id"], entry["title"], entry["mimeType"]) ==
            (transport.file_id, f"IRSTD-disposable-{run_id}", production.NOTEBOOK)
            and not entry.get("labels", {}).get("trashed", False), "Disposable Drive fixture identity differs.")


def allocate_fixture(http, run_id, production):
    collection = production.ConditionalDriveFile(http, "generateIds")
    response, _ = collection.read_response("allocate_replacement_fixture", collection.url, {"maxResults": 1})
    file_id, = response.json()["ids"]
    require(file_id not in production.NOTEBOOK_IDS.values(), "Refusing a production notebook file ID.")
    created = collection.request("POST", FILES, json={"id": file_id, "title": f"IRSTD-disposable-{run_id}",
                                                       "mimeType": production.NOTEBOOK})
    require(created is not None and created.status_code in {200, 201}, "Drive fixture creation was unconfirmed.")
    return file_id


def position(state):
    return {"epoch": state["epoch"], "phase": state["phase"], "samples": state["cursor"]["samples"],
            "optimizer_step": state["global_optimizer_step"], "optimizer_attempts": state["optimizer_attempts"]}


def checkpoint_receipt(store, state, production):
    ref = store.source
    slot = store.backend.directory / f"commit-{ref['sequence'] % 2}.json"
    commit = production.manual.read_record(slot)
    require(commit["refs"]["latest_step.pt"] == ref and commit["owner"] == store.owner["uuid"],
            "Drive journal readback disagrees with the checkpoint.")
    watermark = f"{ref['sequence']}:{ref['id']}:{store.owner['uuid']}"
    require(store.writer.read()[2].get(production.HEAD_KEY) == watermark, "Drive watermark readback differs.")
    return {"checkpoint": ref, "position": position(state), "cursor_sha256": production.protocol.fingerprint(state["cursor"]),
            "checkpoint_owner": store.owner["uuid"], "watermark": watermark}


def reject_stale_owner(http, writer, former, committed, diagnostics, production):
    stale = production.DriveWriter(http, writer.transport.file_id, diagnostic=diagnostics.append)
    stale.owner = former["writer"]
    try:
        stale.checkpoint(committed["checkpoint"], committed["checkpoint_owner"])
    except PermissionError as error:
        require("no longer holds" in str(error), f"Unexpected stale-writer failure: {error}")
    else:
        raise RuntimeError("The former owner reached checkpoint publication.")
    etag, properties, values = writer.read()
    require(values[production.WRITER_KEY] == writer.owner and values[production.HEAD_KEY] == committed["watermark"],
            "The writer or watermark changed unexpectedly.")
    stale.transport.update(etag, properties, {production.HEAD_KEY: f"1:{uuid.uuid4().hex}:{committed['checkpoint_owner']}"},
                           operation="replacement_stale_checkpoint_patch", stale_etag=former["etag"])
    require(writer.read()[2] == values, "Stale publication changed the metadata.")
    require(any(event.get("operation") == "replacement_stale_checkpoint_patch"
                and event.get("http_status") == 412
                and event.get("actual_conditional_behavior") == "stale_precondition_verified" for event in diagnostics),
            "The stale PATCH was not verified as HTTP 412.")


def run_acceptance(http, work, run, stop_evidence, production, fixture):
    manual = production.manual
    run_id = manual.integration_id(run.name)
    seed_mode = ACTION == "seed"
    boot_id = str(uuid.UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    base = {"run_id": run_id, "runtime": production.launch.runtime_id(), "attempt": uuid.uuid4().hex}
    diagnostics = []
    previous = None
    # Construct the actual packaged fixture before creating a Drive folder, notebook, or writer claim.
    case = fixture.SyntheticRun(work / "toy", initial=1, batch=1, accumulation=4, size=13, device="cpu")
    case.identity["runtime"] = {"device": "cpu", "torch_version": str(torch.__version__),
                                "python_version": list(sys.version_info[:3])}
    print(f"Fixture ID: {run_id}", flush=True)
    if seed_mode:
        run.parent.mkdir(exist_ok=True)
        run.mkdir()
        file_id = allocate_fixture(http, run_id, production)
    else:
        require(not (run / "acceptance.json").exists(), "This fixture already has a completed acceptance receipt.")
        previous = manual.read_record(run / "seed.json")
        require(previous["run_id"] == run_id and previous["pins"] == PINS, "Seed scope or release pins differ.")
        require(previous["boot_id"] != boot_id, "Recovery requires a different CPU VM boot ID.")
        file_id = previous["drive_file_id"]

    writer = production.DriveWriter(http, file_id, diagnostic=diagnostics.append)
    check_fixture_file(writer.transport, run_id, production)
    if previous:
        values = writer.read()[2]
        require(values.get(production.WRITER_KEY) == previous["writer"] and
                values.get(production.HEAD_KEY) == previous["committed"]["watermark"],
                "The seed holder or committed watermark differs from the signed seed receipt.")
    writer.probe()
    handoff = None if seed_mode else {"run_id": run_id, "previous_attempt": previous["attempt"],
                                      "previous_runtime_stopped": True, "evidence": stop_evidence}
    if previous:
        try:
            writer.claim(base, None, previous, new=False)
        except PermissionError as error:
            require("held" in str(error), f"Unexpected takeover failure: {error}")
        else:
            raise RuntimeError("The held writer was replaced without termination evidence.")
    writer.claim(base, handoff, previous, new=seed_mode)

    evidence = {**base, "boot_id": boot_id, "pins": PINS, "drive_file_id": file_id,
                "writer": writer.owner, "scientific_optimizer_updates": 0}
    try:
        execution = fixture.execution(1, mode="initial" if seed_mode else "continue", cap=1)
        store = production.ProductionCheckpoints(case.directory, run / "checkpoints", run / "epoch_archive",
                                                  case.identity, case.emit, writer, {"run_id": run_id,
                                                  "companion_sha256": PINS[COMPANION]}, "cpu", execution)
        case.store = case.run.store = store
        expected_samples, expected_updates = (8, 2) if seed_mode else (12, 3)
        case.run.pause_request = lambda: "fixture_boundary" if len(case.consumed) == (8 if seed_mode else 4) else None
        if previous:
            restored = checkpoint_receipt(store, store.open(new=False, verify_state=case.run.restore), production)
            require(restored == previous["committed"], "The replacement did not restore the exact seed checkpoint and cursor.")
            reject_stale_owner(http, writer, previous, restored, diagnostics, production)
            evidence.update(handoff=handoff, former_writer=previous["writer"], restored=restored,
                            takeover_without_evidence_rejected=True, stale_owner_publication_rejected=True,
                            stale_drive_patch_http_status=412)
        before = fixture.SYNTHETIC_UPDATES
        result = case.fit(execution, new=seed_mode)
        saved = store.load(store.source)
        require((result["status"], result["reason"], saved["cursor"]["samples"], saved["global_optimizer_step"]) ==
                ("Paused", "fixture_boundary", expected_samples, expected_updates), "Unexpected synthetic pause or cursor.")
        evidence["committed"] = checkpoint_receipt(store, saved, production)
        evidence["synthetic_optimizer_updates"] = fixture.SYNTHETIC_UPDATES - before
        evidence["events"] = [event for event in case.events if event["event"] in
                              {"resume", "e01_resume_source", "mounted_readback_verified", "checkpoint_verified"}]
        if previous:
            parent = previous["committed"]["checkpoint"]
            require(saved["parent"] == {"owner": previous["committed"]["checkpoint_owner"],
                                        **{key: parent[key] for key in ("id", "sequence", "sha256")}}
                    and store.source["sequence"] == parent["sequence"] + 1
                    and evidence["synthetic_optimizer_updates"] == 1, "The next generation did not advance the seed exactly once.")
        else:
            require(evidence["synthetic_optimizer_updates"] == 2, "The seed did not apply exactly two toy updates.")
            evidence["etag"] = writer.read()[0]
    except Exception as error:
        manual.publish_record(run / f"failed-{base['attempt']}.json", {
            **evidence, "marker": "CPU FIXTURE FAILED", "error_type": type(error).__name__,
            "observed_utc": datetime.now(timezone.utc).isoformat(), "drive_events": diagnostics,
        })
        raise
    finally:
        if not seed_mode:
            writer.release()
    if previous:
        values = writer.read()[2]
        require(values.get(production.WRITER_KEY) == f"{base['attempt']}:released" and
                values.get(production.HEAD_KEY) == evidence["committed"]["watermark"], "Final writer release readback differs.")
        evidence["writer_after_release"] = values[production.WRITER_KEY]
    evidence.update(observed_utc=datetime.now(timezone.utc).isoformat(), drive_events=diagnostics,
                    marker="PRODUCTION V1.2.1 CPU SEED VERIFIED" if seed_mode else
                    "PRODUCTION V1.2.1 REPLACEMENT VM ACCEPTANCE PASS")
    receipt_path = run / ("seed.json" if seed_mode else "acceptance.json")
    manual.publish_record(receipt_path, evidence)
    print(evidence["marker"], flush=True)
    print(f"Saved and read back: {receipt_path}", flush=True)


def execute():
    require(ACTION in {"seed", "recover"}, "Use seed or recover.")
    smi = shutil.which("nvidia-smi")
    gpu_attached = (smi and subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=5).stdout.startswith("GPU "))
    require(sys.platform == "linux" and not torch.cuda.is_available() and not gpu_attached,
            "Use a separate CPU Colab runtime. This cell refuses GPU runtimes.")
    stop_evidence = ""
    run_id = PREFIX + uuid.uuid4().hex
    if ACTION == "recover":
        run_id = input("Fixture ID printed by VM A: ").strip()
        require(re.fullmatch(PREFIX + r"[0-9a-f]{32}", run_id), "Expected a v1.2.1 disposable fixture ID.")
        stop_evidence = input("Record when and how you verified VM A was terminated in Colab Manage sessions: ").strip()
        require(stop_evidence, "Verified termination evidence is required.")
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
    require(ROOT.is_dir(), "The expected E01 Drive directory is unavailable.")
    auth.authenticate_user()
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    with TemporaryDirectory(prefix="e01-replacement-cpu-", dir="/content") as temporary:
        work = Path(temporary)
        stage_fixture(work)
        source_roots = [work, work / "notebooks", work / "tests"]
        module_names = {path.stem for folder in source_roots for path in folder.glob("*.py")}
        cached_modules = {name: sys.modules.pop(name) for name in module_names if name in sys.modules}
        original_path = sys.path[:]
        sys.path[:0] = [str(folder) for folder in source_roots]
        try:
            import e01_colab_production as production
            from e01_colab_preflight import _fixture

            fixture = _fixture(work)
            with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
                run_acceptance(http, work, ROOT / "integration" / run_id, stop_evidence, production, fixture)
        finally:
            sys.path[:] = original_path
            for name in module_names:
                sys.modules.pop(name, None)
            sys.modules.update(cached_modules)


execute()
