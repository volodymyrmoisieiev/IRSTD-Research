"""Validate and reconcile the named U-Net G2 without running a scientific update."""

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_manual as manual
import e01_colab_production as production
import e01_full_training as full
import pilot_data
import training_state as training
from drive_conditional import FILES, FIELDS, NOTEBOOK, ConditionalDriveFile, verify_disposable_drive
from e01_full_checkpoints import Checkpoints
from UNet_Drive_Fence_v1 import (VERSION, FenceConflict, ReconciledWriter, canonical_pair,
                                 committed_reference, watermark)


RUN = "full-e01-unet-base32-s2026"
FILE = __import__("os").getenv("IRSTD_UNET_NOTEBOOK_ID", "")
ATTEMPT = "c4eb6e986bc04f6b8a0f46b6291affc5"
PARENT = "f4fa94a702a44b37b48f473f67de5a9b"
PARENT_SHA = "fbe29598dbd96903499d274c115c9e69cc955b1d0352a57bf87a8f1641ab9032"
GENERATION = "6bd7dc018cb14409a6bd5c60d4543eb1"
GENERATION_SHA = "d96c066577a5d2ff531bd4f453c2a7a199a92165f9495f18a0393c6db2ac25b1"
PACKAGE = "1dc52b7c7defbe8a6f46ce30e4299b7023f6a266b0b5ed29825e594f3905092a"
COMPANION = "dd4159604c946a43f08e80cdd29f13f7d621c6a8bfa8f0d0b57d7f802a088eeb"
RECOVERY = "unet-g1-bf16-v1"
RECOVERY_SHA = "57154992bac471b0cf1cda4bad061357c86cd9429c1ace63b3055bcd925cf64b"
RECOVERY_RECEIPT = "c63f5dd33db00a5f215c3acb15e811925257617506faeea96e95a18a7005294b"
WORK = Path("/content/irstd-e01-unet-production-v121")
ROOT = Path("/content/drive/MyDrive/IRSTD-Research/IRSTD-Full/E01")
CACHE = Path("/content/irstd-e01-cache/IRDST_real_train_only")
LIVE_CASES = ("normal_and_idempotent", "unrelated_metadata", "competing_writer", "changed_parent",
              "repeated_412_and_release", "injected_500_503", "ambiguous_success",
              "interrupted_journal_and_exact_restore")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def open_verified(directory, project, *, flat=False):
    owner = manual.read_record(directory / "full_run.json")
    store = Checkpoints(directory, owner["identity"], emit)
    store.owner = owner
    records = {record["sequence"]: record for record in store.read_records()}
    require(set(records) == {1, 2}, "Both exact, valid journal slots are required.")
    parent = records[1]["refs"]["latest_step.pt"]
    target = records[2]["refs"]["latest_step.pt"]
    require((parent["id"], parent["sha256"]) == (PARENT, PARENT_SHA)
            and (target["id"], target["sha256"], target["bytes"]) == (GENERATION, GENERATION_SHA, 93362171)
            and records[2]["refs"] == {"latest_step.pt": target, "previous_step.pt": parent},
            "The candidate journal or committed parent differs.")

    def payload(ref):
        return store.load(ref, directory / f"{ref['id']}.pt" if flat else None)

    g1, saved = payload(parent), payload(target)
    config = owner["identity"]["config"]
    parent_fields = {key: parent[key] for key in ("id", "sequence", "sha256")} | {"owner": owner["uuid"]}
    require(saved["parent"] == parent_fields and g1["parent"] is None
            and (g1["epoch"], g1["cursor"]["samples"], g1["global_optimizer_step"]) == (1, 0, 0)
            and (saved["epoch"], saved["cursor"]["samples"], saved["global_optimizer_step"]) == (1, 4604, 1151)
            and saved["optimizer_attempts"] == 1151 and saved["overflow_total"] == 0
            and saved["pause_reason"] is None and saved["phase"] == "train",
            "Checkpoint ownership, phase, parent, cursor or counters differ.")
    require(saved["unet_recovery"] == {"version": RECOVERY, "precision": "bf16", "source": parent,
                                      "worker_sha256": RECOVERY_SHA, "receipt_sha256": RECOVERY_RECEIPT,
                                      "scaler_active": False}
            and saved["e01_operations_sha256"] == COMPANION
            and saved["e01_operational_gpu"] == "l4"
            and saved["e01_operational_runtime"] == g1["e01_operational_runtime"]
            and equal(saved["scaler"], g1["scaler"]), "BF16 lineage or inactive scaler provenance differs.")
    require(config["run_id"] == RUN and config["model"] == "unet" and config["model_variant"] == "base_32"
            and config["seed"] == 2026 and config["learning_rate"] == 0.001 and config["max_epochs"] == 12
            and config["physical_batch_size"] == 1 and config["accumulation_steps"] == 4
            and config["pos_weight"] == 1000 and config["validation_amp"] is False,
            "Frozen U-Net settings differ.")
    launch.package_tree(project, json.loads((project / "PACKAGE_MANIFEST.json").read_bytes()))
    notebook = project / "notebooks/05_UNet.ipynb"
    kernels, model_name, sample_name, code = full.notebook_kernels(notebook, "unet")
    for name in ("e01_full_training.py", "e01_full_checkpoints.py", "e01_full_protocol.py",
                 "e01_full_policy.json", "training_state.py", "pilot_data.py"):
        code[name] = training.manifest_digest(notebook.with_name(name))
    roles, manifest = cache.frozen_roles(project)
    train = full.protocol.authorized_records(roles, "full_train")
    frozen_code = owner["identity"]["code"]
    # AST serialization is Python-minor-specific. Live reconciliation checks every fingerprint.
    if flat and platform.python_version_tuple()[:2] != tuple(saved["e01_operational_runtime"]["python_version"].split(".")[:2]):
        code = {name: value for name, value in code.items() if not name.endswith(".ipynb")}
        frozen_code = {name: value for name, value in frozen_code.items() if not name.endswith(".ipynb")}
    require(frozen_code == code and owner["identity"]["manifest"] == manifest
            and config["architecture"] == kernels["MODEL_CONFIG"]
            and saved["plan"] == g1["plan"] == full.epoch_plan(len(train), 2026, 1),
            "Frozen code, manifest, architecture or ordered sample and flip plan differ.")
    require(equal(saved["scheduler"], g1["scheduler"]) and saved["learning_rates"] == [0.001]
            and equal(saved["optimizer"]["param_groups"], g1["optimizer"]["param_groups"]),
            "Scheduler, learning rates or AdamW groups changed before validation.")
    training.seed_randomness(2026, cuda=not flat and torch.cuda.is_available())
    model = kernels[model_name](**config["architecture"])
    initial = owner["identity"]["initial_model_sha256"]
    require(initial == training.initial_model_digest(SimpleNamespace(state_dict=lambda: g1["model"])),
            "G1 does not contain the frozen model initialization.")
    if not flat:
        require(training.initial_model_digest(model) == initial, "The original runtime initialization differs.")
    model.load_state_dict(saved["model"], strict=True)
    optimizer, scheduler, _ = kernels["create_optimizer"](model, config | {"amp": False})
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    require(equal(scheduler.state_dict(), g1["scheduler"]), "Restored scheduler differs.")
    for value in saved["model"].values():
        require(value.dtype == torch.float32 and torch.isfinite(value).all().item(), "Nonfinite or non-FP32 model value.")
    for param in model.parameters():
        entry = optimizer.state[param]
        require(set(entry) == {"step", "exp_avg", "exp_avg_sq"} and entry["step"].item() == 1151
                and all(value.dtype == torch.float32 and torch.isfinite(value).all().item()
                        for value in entry.values())
                and all(entry[key].shape == param.shape for key in ("exp_avg", "exp_avg_sq")),
                "AdamW tensor layout, counters, dtype or finiteness differs.")
    rng = saved["rng"]
    require(len(rng["torch_cuda"]) == 1 and rng["torch_cuda"][0].dtype == torch.uint8
            and rng["torch_cuda"][0].numel() == g1["rng"]["torch_cuda"][0].numel(),
            "CUDA RNG schema differs from G1.")
    training.restore_rng(rng, same_cuda=False, cuda=False, fallback_seed=None)
    observed_rng = training.rng_state(cuda=False)
    require(all(equal(rng[k], observed_rng[k]) for k in ("python", "numpy", "torch_cpu")), "CPU RNG round-trip differs.")
    cursor = saved["cursor"]["samples"]
    next_record = train[saved["plan"]["indices"][cursor]]
    return SimpleNamespace(store=store, records=records, owner=owner, parent=parent, target=target, saved=saved,
                           kernels=kernels, model_name=model_name, sample_name=sample_name, train=train,
                           roles=roles, next_sample=next_record["image_id"], next_flip=saved["plan"]["flips"][cursor])


def restore_l4(verified, saved, directory):
    # This reads one already-allowlisted frame and performs no forward pass or optimizer step.
    source = ROOT / "packages" / f"{RECOVERY}.py"
    require(training.manifest_digest(source) == RECOVERY_SHA, "The accepted BF16 worker differs.")
    spec = importlib.util.spec_from_file_location("unet_numerical_recovery", source)
    recovery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recovery)

    info = launch.environment(gpu=True, strict=True)
    require(production.runtime_gpu(info) == "l4" and torch.cuda.is_bf16_supported(including_emulation=False),
            "The existing L4 with native BF16 is required for the GPU round-trip.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", torch.cuda.current_device())
    kernels = verified.kernels
    signature = full.runtime_fingerprint({"environment": "Managed"}, device) | {
        "numpy": np.__version__, "opencv": kernels["cv2"].__version__, "pillow": kernels["Image"].__version__,
        "torch_config": torch.__config__.show()}
    production.verify_transition(RUN, saved["e01_operational_runtime"], signature, "l4", "l4",
                                 verified.target, None)
    receipt = json.loads(cache.receipt_path(CACHE).read_bytes())
    require(receipt["archive_sha256"] == cache.ARCHIVE_SHA256
            and receipt["roles_sha256"] == full.protocol.fingerprint(verified.roles), "Verified cache receipt differs.")

    def load_frame(record):
        image_path = full.protocol.cache_path(CACHE, vars(record), "image_path")
        mask_path = full.protocol.cache_path(CACHE, vars(record), "mask_path")
        image, mask = (kernels["load_grayscale"](path) for path in (image_path, mask_path))
        require(image.dtype == np.uint8 and image.shape == mask.shape == (int(record.image_height), int(record.image_width))
                and pilot_data.pixel_digest(image) == record.pixel_sha256
                and int(np.count_nonzero(mask)) == int(record.mask_foreground_pixels)
                and training.manifest_digest(mask_path) == receipt["mask_sha256"][record.image_id],
                "Next frame or mask differs from the verified cache.")
        return image, mask

    def sample(index, flip):
        item = kernels[verified.sample_name](SimpleNamespace(**verified.train[index]), "Train", augment=True,
                                              rng=SimpleNamespace(random=lambda: 0.0 if flip else 1.0))
        for key in ("image", "target", "valid_mask"):
            item[key] = torch.from_numpy(item[key])
        return item

    kernels["load_final_frame"] = load_frame
    config = verified.owner["identity"]["config"]
    model = kernels[verified.model_name](**config["architecture"]).to(device)
    optimizer, scheduler, scaler = kernels["create_optimizer"](model, config | {"amp": False})
    dataset = {"train_size": len(verified.train), "train_sample": sample}
    run = recovery.RecoveryRun(model, optimizer, scheduler, scaler, device, config, kernels, dataset,
                               None, directory, emit)
    run.restore(saved)
    recovery.check_fp32_state(model, optimizer)
    require(equal(training.rng_state(cuda=True), saved["rng"]) and not scaler.is_enabled()
            and run.interval == 300 and run.cursor["samples"] == 4604, "Restored CUDA RNG, scaler or cursor differs.")
    next_batch = next(iter(run.loader(optimize=True)))["metadata"][0]
    require((next_batch["image_id"], next_batch["flipped"]) == (verified.next_sample, verified.next_flip),
            "The resumed loader's very next frame or flip differs.")
    return {"gpu": info["gpu"], "samples": run.cursor["samples"], "optimizer_step": run.state["global_optimizer_step"],
            "next_sample": verified.next_sample, "next_flip": verified.next_flip, "scientific_optimizer_updates": 0}


def preserve(source, destination, sha=None):
    digest = sha or training.manifest_digest(source)
    if not destination.exists():
        with TemporaryDirectory(dir=destination.parent) as directory:
            staged = Path(directory) / destination.name
            with source.open("rb") as original, staged.open("xb") as copy:
                shutil.copyfileobj(original, copy, 8 * 1024**2)
            require(training.manifest_digest(staged) == digest, f"Staged evidence differs for {source.name}.")
            if not destination.exists():
                staged.replace(destination)
    require(training.manifest_digest(destination) == digest, f"Preserved evidence differs for {source.name}.")
    return digest


def expect_conflict(call, text):
    try:
        call()
    except FenceConflict as error:
        require(text in str(error), str(error))
    else:
        raise RuntimeError(f"Expected safe conflict for {text}.")


class Intercept:
    def __init__(self, http, before=None, *, response=None, count=1):
        self.http, self.before, self.response, self.left = http, before, response, count
        self.statuses = []
        self.conditions = []

    def get(self, *args, **kwargs):
        return self.http.get(*args, **kwargs)

    def patch(self, *args, **kwargs):
        from requests import Response

        self.conditions.append(kwargs["headers"]["If-Match"])
        if self.left:
            index = self.left
            self.left -= 1
            if self.before:
                self.before()
            if self.response:
                result = Response()
                result.status_code = self.response[index - 1]
                self.statuses.append(result.status_code)
                return result
        result = self.http.patch(*args, **kwargs)
        self.statuses.append(result.status_code)
        return result


def live_acceptance(http, verified, directory, backup, *, gpu):
    owner_id = verified.owner["uuid"]
    parent = watermark(verified.parent, owner_id)
    target = watermark(verified.target, owner_id)
    held = uuid.uuid4().hex + ":held"
    results = {}
    verify_disposable_drive(http, NOTEBOOK, diagnostic=lambda _: None)

    def exercise(name, case):
        data = {"title": "IRSTD-U-Net-disposable-" + uuid.uuid4().hex, "mimeType": NOTEBOOK, "properties": [
                    {"visibility": "PUBLIC", "key": key, "value": value}
                    for key, value in ((production.WRITER_KEY, held), (production.HEAD_KEY, parent))]}
        response = http.post(FILES, params={"fields": "id,title"}, json=data, timeout=15)
        response.raise_for_status()
        file = response.json()
        require(file["title"] == data["title"] and file["id"] != FILE, "Disposable Drive fixture differs.")
        try:
            transport = ConditionalDriveFile(http, file["id"], diagnostic=lambda _: None)
            require(canonical_pair(transport.read()[2]) == (held, parent), "Unexpected fixture properties.")

            def writer(session=http):
                result = ReconciledWriter(session, file["id"], diagnostic=lambda _: None,
                                          sleep=lambda delay: time.sleep(min(delay, 0.1)))
                result.owner, result.head, result.capability_verified = held, parent, True
                return result

            def change(values):
                etag, properties, _ = transport.read()
                transport.update(etag, properties, values, operation="test_fixture_mutation")

            def mutate():
                change({"unrelated_fixture": uuid.uuid4().hex})

            results[name] = case(writer, transport, change, mutate)
            emit("disposable_drive_pass", case=name, evidence=results[name])
        finally:
            response = http.post(f"{FILES}/{file['id']}/trash", timeout=15)
            response.raise_for_status()

    def normal(writer, transport, change, mutate):
        current = writer()
        require(current.checkpoint(verified.target, owner_id) == "committed" and
                current.checkpoint(verified.target, owner_id) == "already_committed", "Idempotent checkpoint differs.")
        current.release()
        require(canonical_pair(transport.read()[2]) == (held.replace(":held", ":released"), target),
                "Release or intended head differs.")
        return "real PATCH, verified idempotence and release"

    def unrelated(writer, transport, change, mutate):
        wrapped = Intercept(http, mutate)
        current = writer(wrapped)
        current.checkpoint(verified.target, owner_id)
        require(wrapped.statuses == [412, 200] and len(set(wrapped.conditions)) == 2
                and "unrelated_fixture" in transport.read()[2], "Unrelated metadata was lost or ETag remained stale.")
        return wrapped.statuses

    def competitor(writer, transport, change, mutate):
        other = uuid.uuid4().hex

        def take():
            challenger = ReconciledWriter(http, transport.file_id, diagnostic=lambda _: None)
            challenger.capability_verified = True
            previous = held.removesuffix(":held")
            challenger.claim({"attempt": other, "run_id": "disposable", "runtime": "fixture-new"},
                             {"previous_attempt": previous, "run_id": "disposable",
                              "previous_runtime_stopped": True, "evidence": "disposable competing writer fixture"},
                             {"attempt": previous, "runtime": "fixture-old"}, new=False)

        wrapped = Intercept(http, take)
        expect_conflict(lambda: writer(wrapped).checkpoint(verified.target, owner_id), "writer ownership")
        require(wrapped.statuses == [412] and canonical_pair(transport.read()[2]) == (other + ":held", parent),
                "Competing writer or parent was overwritten.")
        return wrapped.statuses

    def parent_changed(writer, transport, change, mutate):
        other = watermark({"sequence": 2, "id": uuid.uuid4().hex}, owner_id)
        wrapped = Intercept(http, lambda: change({production.HEAD_KEY: other}))
        expect_conflict(lambda: writer(wrapped).checkpoint(verified.target, owner_id), "checkpoint parent")
        require(wrapped.statuses == [412] and canonical_pair(transport.read()[2]) == (held, other),
                "Unexpected parent was overwritten.")
        return wrapped.statuses

    def exhausted(writer, transport, change, mutate):
        wrapped = Intercept(http, mutate, count=4)
        current = writer(wrapped)
        expect_conflict(lambda: current.checkpoint(verified.target, owner_id), "bounded retry limit")
        require(wrapped.statuses == [412] * 4 and len(set(wrapped.conditions)) == 4, "Retries were not bounded or fresh.")
        current.release()
        require(wrapped.statuses == [412] * 4 + [200]
                and canonical_pair(transport.read()[2]) == (held.replace(":held", ":released"), parent),
                "Writer release after failure did not preserve the parent.")
        return wrapped.statuses

    def transient(writer, transport, change, mutate):
        wrapped = Intercept(http, response=(503, 500), count=2)
        writer(wrapped).checkpoint(verified.target, owner_id)
        require(wrapped.statuses == [500, 503, 200] and canonical_pair(transport.read()[2]) == (held, target),
                "Transient response handling differed.")
        return wrapped.statuses

    def ambiguous(writer, transport, change, mutate):
        class LostResponse(Intercept):
            def patch(self, *args, **kwargs):
                from requests.exceptions import Timeout

                response = super().patch(*args, **kwargs)
                response.raise_for_status()
                raise Timeout()

        wrapped = LostResponse(http)
        writer(wrapped).checkpoint(verified.target, owner_id)
        require(wrapped.statuses == [200] and canonical_pair(transport.read()[2]) == (held, target),
                "An already committed write was repeated or lost.")
        return wrapped.statuses

    def orphan(writer, transport, change, mutate):
        records = list(verified.records.values())
        expect_conflict(lambda: committed_reference(records, parent, owner_id), "Unpublished")
        current = writer()
        # Publish the already persisted candidate through the actual pinned journal-to-watermark backend.
        backend = production.ArchiveGenerations(backup, backup, current)
        backend.publish(verified.records[2] | {"record_sha256": full.protocol.fingerprint(verified.records[2])})
        require(canonical_pair(transport.read()[2]) == (held, target)
                and committed_reference(records, target, owner_id) == verified.target, "Orphan reconciliation differed.")
        with TemporaryDirectory(dir=directory) as local:
            store = manual.MountedCheckpoints(local, backup, verified.owner["identity"], emit)
            restored = store.open(new=False)
            require(store.source == verified.target and restored["cursor"]["samples"] == 4604,
                    "Exact disposable journal restored a different checkpoint.")
            return (restore_l4(verified, restored, local) if gpu else
                    {"samples": 4604, "optimizer_step": 1151, "gpu_check": "not run"})

    for name, case in zip(LIVE_CASES, (normal, unrelated, competitor, parent_changed, exhausted,
                                      transient, ambiguous, orphan), strict=True):
        exercise(name, case)
    return results


def reconcile_g2(http, verified, run, audit, tests, failed):
    require(tests.get("interrupted_journal_and_exact_restore", {}).get("samples") == 4604,
            "The disposable restoration did not pass.")
    parent = watermark(verified.parent, verified.owner["uuid"])
    target = watermark(verified.target, verified.owner["uuid"])
    released = f"{ATTEMPT}:released"
    # A temporary held token fences promotion while retaining the existing scientific attempt receipt.
    def intent_for(runtime):
        ticket = full.protocol.fingerprint([RUN, ATTEMPT, verified.target["sha256"], VERSION, runtime])[:32] + ":held"
        return {"run_id": RUN, "failed_attempt": ATTEMPT, "parent": verified.parent, "checkpoint": verified.target,
                "maintenance_writer": ticket, "runtime": runtime, "scientific_optimizer_updates": 0}

    proof = intent_for(launch.runtime_id())
    ticket = proof["maintenance_writer"]
    intent = audit / f"reconciliation-intent-{ticket.removesuffix(':held')}.json"
    observer = ReconciledWriter(http, FILE, diagnostic=lambda _: None)
    observer.capability_verified = True  # The same session just passed the disposable probe.
    with training.run_lock(Path("/content/irstd-e01-writer-locks") / RUN):
        require(manual.read_record(run / "manual/last_attempt.json") == failed,
                "Scientific attempt receipt changed before reconciliation.")
        require(not (run / "manual/terminal.json").exists() and not (run / "pause.request.json").exists(),
                "The scientific run is terminal or an operator pause is pending.")
        present = canonical_pair(observer.read()[2])
        require(present in {(released, parent), (ticket, parent), (ticket, target), (released, target)},
                "Canonical writer or checkpoint lineage changed.")
        if present == (released, target):
            recorded = [manual.read_record(path) for path in audit.glob("reconciliation-intent-*.json")]
            verified_intents = [item for item in recorded if item == intent_for(item["runtime"])]
            require(verified_intents, "Committed G2 has no matching signed reconciliation intent.")
            proof = verified_intents[0]
        elif intent.exists():
            require(manual.read_record(intent) == proof, "Maintenance intent differs from the current runtime.")
        else:
            require(present == (released, parent), "Existing reconciliation has no signed intent.")
            manual.publish_record(intent, proof)
        # Reopen both journal slots and hash the payloads again while the local production lock is held.
        for number, record in verified.records.items():
            require(manual.read_record(run / f"manual/checkpoints/commit-{number % 2}.json") == record,
                    "Checkpoint journal changed before maintenance claim.")
        for ref in (verified.parent, verified.target):
            require(training.manifest_digest(verified.store.backend.payload(ref)) == ref["sha256"],
                    "Checkpoint bytes changed before maintenance claim.")
        if present != (released, target):
            if present == (released, parent):
                observer.reconcile(present, (ticket, parent), operation="claim_checkpoint_reconciliation")
            observer.owner, observer.head = ticket, parent
            try:
                observer.checkpoint(verified.target, verified.owner["uuid"])
            finally:
                observed = canonical_pair(observer.read()[2])
                require(observed in {(ticket, parent), (ticket, target)},
                        "Maintenance fence changed before release.")
                observer.reconcile(observed, (released, observed[1]), operation="release_checkpoint_reconciliation")
        require(canonical_pair(observer.read()[2]) == (released, target), "Canonical G2 read-back or writer release differs.")
    return proof | {"status": "PASS", "canonical_head": target, "canonical_writer": released,
                    "samples": 4604, "optimizer_step": 1151}


def live(gpu, promote):
    from google.auth import default
    from google.auth.transport.requests import AuthorizedSession

    started = time.monotonic()
    project = WORK / "packages" / PACKAGE
    run = ROOT / "runs" / RUN
    manual.check_mount(ROOT)
    if gpu:
        require(production.runtime_gpu(launch.environment(gpu=True, strict=True)) == "l4",
                "The prior L4 is required for the GPU check.")
    verified = open_verified(run / "manual/checkpoints", project)
    failed_path = run / "attempts" / ATTEMPT
    failed = manual.read_record(failed_path / "manual_attempt.json")
    authorization = manual.read_record(failed_path / "authorization.json")
    recorded_runtime = manual.read_record(failed_path / "runtime.json")
    require(failed == manual.read_record(run / "manual/last_attempt.json")
            and failed["attempt"] == ATTEMPT and failed["run_id"] == RUN
            and authorization["precision_recovery"]["worker_sha256"] == RECOVERY_SHA
            and authorization["precision_recovery"]["receipt_sha256"] == RECOVERY_RECEIPT
            and recorded_runtime["package"] == PACKAGE and recorded_runtime["companion"] == COMPANION,
            "Failed attempt evidence does not match the verified BF16 lineage.")
    if gpu:
        emit("l4_runtime", reusing_failed_attempt_runtime=launch.runtime_id() == failed["runtime"])
    audit = ROOT / "diagnostics" / VERSION / GENERATION
    backup = audit / "checkpoint-evidence"
    (backup / "generations").mkdir(parents=True, exist_ok=True)
    evidence_dir = run / "manual/checkpoints"
    for name in ("full_run.json", "commit-0.json", "commit-1.json"):
        preserve(evidence_dir / name, backup / name)
    for ref in (verified.parent, verified.target):
        name = ref["id"] + ".pt"
        preserve(evidence_dir / "generations" / name, backup / "generations" / name, ref["sha256"])
    for name in ("events.jsonl", "authorization.json", "manual_attempt.json", "runtime.json"):
        preserve(failed_path / name, audit / name)
    cred, _ = default(scopes=["https://www.googleapis.com/auth/drive"])
    with AuthorizedSession(cred, max_refresh_attempts=0) as http:
        observe = ReconciledWriter(http, FILE, diagnostic=lambda _: None)
        original = canonical_pair(observe.read()[2])
        emit("canonical_before", writer=original[0], head=original[1])
        tests = live_acceptance(http, verified, WORK, backup, gpu=gpu)
        require(canonical_pair(observe.read()[2]) == original, "Disposable tests changed the canonical fence.")
        result = reconcile_g2(http, verified, run, audit, tests, failed) if promote else None
        receipt = {"status": "PASS", "version": VERSION, "tests": tests, "canonical_before": original,
                   "canonical_after": canonical_pair(observe.read()[2]), "reconciliation": result,
                   "module_sha256": training.manifest_digest(Path(sys.modules[ReconciledWriter.__module__].__file__)),
                   "elapsed_seconds": time.monotonic() - started, "scientific_optimizer_updates": 0}
        name = "acceptance-promoted.json" if promote and gpu else "acceptance-promoted-cpu.json" if promote else "acceptance.json"
        manual.publish_record(audit / name, receipt)
        emit("acceptance_complete", **receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--l4", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    if args.local:
        require(args.project and not args.promote, "Local verification cannot publish.")
        result = open_verified(args.local, args.project, flat=True)
        emit("checkpoint_integrity_pass", checkpoint=result.target, parent=result.parent,
             next_sample=result.next_sample, next_flip=result.next_flip,
             plan_sha256=result.saved["plan"]["sha256"], train_fps=result.saved["cursor"]["train_profile"]["train_images_per_second"])
    else:
        live(args.l4, args.promote)
