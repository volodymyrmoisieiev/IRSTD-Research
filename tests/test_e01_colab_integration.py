"""Synthetic remote-store, ownership, package and allowlist regressions."""

import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from test_e01_full_training import CutPower, SyntheticRun, assert_equal, execution, scientific_history

import e01_colab_data as cache
import e01_colab_launch as launch
import e01_colab_package as package
import e01_full_protocol as protocol
from e01_colab_registry import OwnershipLost, Registry, SQLiteFixtureRows
from e01_colab_remote import DriveBlobs, RemoteCheckpoints, RemoteGenerations


class FixtureBlobs:
    def __init__(self, root, scope):
        self.root = root / scope
        self.root.mkdir(exist_ok=True)
        self.folder = scope
        self.before_upload_returns = None

    def allocate(self):
        return uuid.uuid4().hex

    def upload(self, path, object_id, reference, generation, emit):
        with path.open("rb") as source, (self.root / object_id).open("xb") as destination:
            shutil.copyfileobj(source, destination)
        if self.before_upload_returns:
            self.before_upload_returns()

    def download(self, object_id, reference, path):
        shutil.copyfile(self.root / object_id, path)

    def remove(self, object_id, identifier):
        (self.root / object_id).unlink(missing_ok=True)


def claim(registry, identity, name, *, mode="initial", takeover=None, budget=None):
    return registry.acquire(identity=identity, runtime=f"vm-{name}", worker=f"worker-{name}", attempt=name,
                            mode=mode, takeover=takeover, approval=f"approved-{name}", budget=budget)


def attach(candidate, registry, blobs):
    backend = RemoteGenerations(candidate.directory, registry, blobs, candidate.emit)
    store = RemoteCheckpoints(candidate.directory, candidate.identity, candidate.emit, backend=backend)
    candidate.store = candidate.run.store = store
    return store


def owner_identity(candidate, blobs):
    return {"checkpoint_identity_sha256": protocol.fingerprint(candidate.identity), "drive_folder": blobs.folder}


def takeover_for(registry):
    lease = registry.read()["lease"]
    return {**{key: lease[key] for key in ("runtime", "attempt", "generation")}, "stopped_evidence": "fixture stopped"}


def process_owner(db, run_id, identity, attempt, started, release, result):
    registry = Registry(SQLiteFixtureRows(db), "integration", run_id)
    started.wait(15)
    try:
        owner = claim(registry, identity, attempt)
    except OwnershipLost:
        result.put((run_id, "rejected", None))
    else:
        result.put((run_id, "owned", owner["generation"]))
        release.wait(15)
        registry.release()


class RemoteStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        import torch

        torch.set_num_threads(1)
        self.rows = SQLiteFixtureRows(self.root / "registry.db")
        self.registry = Registry(self.rows, "integration", "first")
        self.blobs = FixtureBlobs(self.root, "first")
        self.fixture = SyntheticRun(self.root / "source", initial=1)
        self.store = attach(self.fixture, self.registry, self.blobs)
        self.identity = owner_identity(self.fixture, self.blobs)
        claim(self.registry, self.identity, "first")

    def interrupt(self, sequence):
        def stop(run, event, fields):
            if event == "checkpoint_verified" and fields["sequence"] == sequence:
                raise CutPower()

        self.fixture.on_event = stop
        with self.assertRaises(CutPower):
            self.fixture.fit()
        self.fixture.on_event = None

    def test_verified_publish_and_uncertain_ack(self):
        self.interrupt(1)
        original = self.registry.publish

        def lost_response(record):
            original(record)
            raise OSError("commit response interrupted")

        with patch.object(self.registry, "publish", side_effect=lost_response):
            self.fixture.run.save()
        self.assertEqual(self.registry.read()["sequence"], 2)
        self.assertIn("remote_commit_reconciled", [event["event"] for event in self.fixture.events])
        self.assertEqual(self.fixture.snapshot()["cursor"]["samples"], 0)

    def test_upload_readback_commit_and_storage_fail_closed(self):
        self.interrupt(1)
        faults = ((self.blobs, "upload"), (self.blobs, "download"), (self.registry, "publish"))
        for obj, method in faults:
            with self.subTest(method=method), patch.object(obj, method, side_effect=OSError(method)):
                with self.assertRaisesRegex(OSError, method):
                    self.fixture.run.save()
                self.assertEqual(self.registry.read()["sequence"], 1)
        with patch("e01_colab_remote.shutil.disk_usage", return_value=shutil._ntuple_diskusage(1, 1, 0)):
            with self.assertRaisesRegex(OSError, "Insufficient VM disk"):
                self.fixture.run.save()
        self.assertEqual(self.registry.read()["sequence"], 1)
        self.assertEqual(self.fixture.snapshot()["sequence"], 1)

    def test_corrupt_or_missing_generation_recovers_previous(self):
        self.interrupt(2)
        latest = self.blobs.root / self.registry.read()["objects"][self.store.source["id"]]["object_id"]
        latest.write_bytes(b"bad bytes")
        for status in ("corrupt", "missing"):
            with self.subTest(status=status):
                fresh = SyntheticRun(self.root / status, initial=1)
                store = attach(fresh, self.registry, self.blobs)
                restored = store.open(new=False, verify_state=fresh.run.restore)
                self.assertEqual((restored["sequence"], restored["cursor"]["samples"]), (1, 0))
                self.assertTrue(next(event for event in fresh.events if event["event"] == "resume")["rollback"])
            latest.unlink(missing_ok=True)

    def test_transfer_during_upload_rejects_stale_writer(self):
        self.interrupt(1)
        replaced = Registry(self.rows, "integration", "first")

        def expire():
            with self.rows.transaction() as connection:
                state = self.rows.lock(connection, self.registry.key)
                state["lease"]["expires_at"] = 0
                self.rows.write(connection, self.registry.key, state)
            with self.assertRaises(OwnershipLost):
                claim(replaced, self.identity, "fresh", mode="continue")
            claim(replaced, self.identity, "fresh", mode="continue", takeover=takeover_for(self.registry))

        self.blobs.before_upload_returns = expire
        with self.assertRaises(OwnershipLost):
            self.fixture.run.save()
        self.assertEqual(replaced.read()["sequence"], 1)
        self.assertEqual(replaced.owner["generation"], 2)
        self.assertNotEqual(replaced.owner["token"], self.registry.owner["token"])
        with self.assertRaises(OwnershipLost):
            self.registry.mark_status({"checkpoint": self.store.source, "status": "Completed"})

    def test_replacement_cache_independence_and_budget_pause_resume(self):
        self.interrupt(2)
        self.registry.release()
        shutil.rmtree(self.root / "source")
        new_registry = Registry(self.rows, "integration", "first")
        claim(new_registry, self.identity, "fresh", mode="continue")

        settings = approved_budget()
        now = [0.0]
        budget = launch.Budget(settings, launch.RUN_IDS["unet"], 0, clock=lambda: now[0])

        def pause_after_one(window, updated):
            recovered.observe_window(window, updated)
            now[0] = budget.limit

        recovered = SyntheticRun(self.root / "replacement", initial=1, pause_request=budget.pause)
        attach(recovered, new_registry, self.blobs)
        recovered.run.window_observer = pause_after_one
        paused = recovered.fit(execution(1, mode="continue"), new=False)
        self.assertEqual((paused["status"], paused["global_optimizer_step"], paused["samples"]), ("Paused", 2, 8))
        new_registry.mark_status(paused)
        new_registry.release()
        finish = Registry(self.rows, "integration", "first")
        claim(finish, self.identity, "third", mode="continue")
        final = SyntheticRun(self.root / "third", initial=1)
        attach(final, finish, self.blobs)
        result = final.fit(execution(1, mode="continue"), new=False)
        self.assertEqual((result["status"], result["reason"], result["global_optimizer_step"]), ("Paused", "initial_review", 3))
        baseline = SyntheticRun(self.root / "baseline", initial=1)
        baseline.fit()
        for key in ("model", "optimizer", "scheduler", "scaler", "rng", "plan", "progress"):
            assert_equal(final.snapshot()[key], baseline.snapshot()[key])
        assert_equal(scientific_history(final.snapshot()["history"]), scientific_history(baseline.snapshot()["history"]))
        self.assertEqual(recovered.consumed + final.consumed, baseline.consumed[4:])

    def test_completed_unfinalized_and_terminal_marker(self):
        self.fixture.run.config["max_epochs"] = 1

        def stop(run, event, fields):
            if event == "checkpoint_verified" and fields["phase"] == "epoch_complete":
                raise CutPower()

        self.fixture.on_event = stop
        with self.assertRaises(CutPower):
            self.fixture.fit()
        self.assertEqual(self.registry.read()["status"]["status"], "Running")
        self.registry.release()
        final_owner = Registry(self.rows, "integration", "first")
        claim(final_owner, self.identity, "finalize", mode="continue")
        finalizer = SyntheticRun(self.root / "finalize", initial=1)
        attach(finalizer, final_owner, self.blobs)
        finalizer.run.config["max_epochs"] = 1
        final = finalizer.fit(execution(1, mode="continue", reviewed=(1,)), new=False, finalize_only=True)
        self.assertEqual((final["status"], len(finalizer.consumed)), ("Completed", 0))
        final_owner.mark_status(final)
        with self.assertRaisesRegex(PermissionError, "immutable"):
            final_owner.mark_status({**final, "status": "Ended"})
        final_owner.release()
        with self.assertRaisesRegex(PermissionError, "completion"):
            claim(Registry(self.rows, "integration", "first"), self.identity, "too-late", mode="continue")

    def test_no_feasible_end_is_fenced_and_terminal(self):
        ref = {"id": "a" * 32, "sequence": 1, "phase": "epoch_complete", "sha256": "0" * 64, "bytes": 1}
        with self.registry.update() as state:
            state["records"] = {"1": {"refs": {"last.pt": ref}}}
            state["sequence"] = 1
        self.registry.mark_status({"checkpoint": ref, "status": "Ended", "reason": "no_feasible_candidate"})
        self.assertEqual(self.registry.read()["status"]["status"], "Ended")
        self.registry.release()
        with self.assertRaisesRegex(PermissionError, "terminal"):
            claim(Registry(self.rows, "integration", "first"), self.identity, "too-late", mode="continue")

    def test_failed_rotation_is_retried_and_isolated(self):
        self.interrupt(1)
        second = FixtureBlobs(self.root, "second")
        unrelated = second.root / "generation"
        unrelated.write_bytes(b"other run")
        with patch.object(self.blobs, "remove", side_effect=OSError("interrupted rotation")):
            for _ in range(5):
                self.fixture.run.save()
        self.assertTrue(any(o["phase"] == "retired" for o in self.registry.read()["objects"].values()))
        self.fixture.run.save()
        state = self.registry.read()
        retained = {ref["id"] for entry in state["records"].values() for ref in entry["refs"].values()}
        self.assertEqual(set(state["objects"]), retained)
        self.assertEqual(len(list(self.blobs.root.iterdir())), len(retained))
        self.assertEqual(unrelated.read_bytes(), b"other run")


class OwnershipTests(unittest.TestCase):
    def test_distinct_and_duplicate_processes(self):
        with TemporaryDirectory() as temporary:
            ctx = multiprocessing.get_context("spawn")
            started, release, result = ctx.Event(), ctx.Event(), ctx.Queue()
            database = str(Path(temporary) / "registry.db")
            processes = [ctx.Process(target=process_owner, args=(database, run_id, {"test": True}, f"attempt-{n}",
                                                                started, release, result))
                         for n, run_id in enumerate(("unet", "dnanet", "segformer", "unet"))]
            for process in processes:
                process.start()
            started.set()
            try:
                received = [result.get(timeout=60) for _ in processes]
                self.assertCountEqual(received, [("unet", "owned", 1), ("unet", "rejected", None),
                                                ("dnanet", "owned", 1), ("segformer", "owned", 1)])
            finally:
                release.set()
                for process in processes:
                    process.join(timeout=10)
                    if process.is_alive():
                        process.terminate()
                        process.join()
            self.assertTrue(all(process.exitcode == 0 for process in processes))

    def test_renewal_and_wrong_fence(self):
        with TemporaryDirectory() as temporary:
            rows = SQLiteFixtureRows(Path(temporary) / "registry.db")
            registry = Registry(rows, "integration", "lease")
            claim(registry, {}, "original")
            prior = registry.read()["lease"]["expires_at"]
            time.sleep(0.02)
            with registry.update(renew=True):
                pass
            self.assertGreater(registry.read()["lease"]["expires_at"], prior)
            old = dict(registry.owner)
            registry.owner["token"] = "wrong"
            with self.assertRaises(OwnershipLost):
                registry.release()
            registry.owner = old
            registry.release()

    def test_shared_budget_pinned_and_charged_once_per_attempt(self):
        with TemporaryDirectory() as temporary:
            rows = SQLiteFixtureRows(Path(temporary) / "registry.db")
            run_id = launch.RUN_IDS["unet"]
            budget = approved_budget()
            first = Registry(rows, "full", run_id)
            claim(first, {}, "one", budget=budget)
            second = Registry(rows, "full", launch.RUN_IDS["dnanet"])
            changed = approved_budget()
            changed["slate"]["reserve_millicu"] = 20
            with self.assertRaisesRegex(PermissionError, "identical"):
                claim(second, {}, "two", budget=changed)
            claim(second, {}, "two", budget=budget)
            first.release()
            capped = {**budget, "attempt_millicu": budget["slate"]["allocations_millicu"][run_id]}
            with self.assertRaisesRegex(PermissionError, "exceed"):
                claim(Registry(rows, "full", run_id), {}, "three", budget=capped)
            second.release()


def approved_budget():
    slate = {"revision": "r1", "previous_revision": None, "reconciliation": None, "approval": "test",
             "total_millicu": 20000, "reserve_millicu": 1000,
             "allocations_millicu": {run_id: 4000 for run_id in launch.RUN_IDS.values()}}
    return {"slate": slate, "attempt_millicu": 2000, "cu_per_hour": 2.0, "rate_source": "user_entered",
            "rate_evidence": "test", "pause_reserve_seconds": 10}


class PackageLaunchAndDataTests(unittest.TestCase):
    def test_package_hash_and_internal_manifest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / package.PACKAGE
            payload = b"fixture"
            manifest = {"version": package.VERSION, "package": package.PACKAGE,
                        "files": {"payload": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}}
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("payload", payload)
                bundle.writestr(package.MANIFEST, json.dumps(manifest))
            self.assertEqual(package.verify_install(archive, package.digest(archive), root / "yes"), manifest)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                package.verify_install(archive, "0" * 64, root / "no")
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("payload", b"another")
                bundle.writestr(package.MANIFEST, json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "file integrity"):
                package.verify_install(archive, package.digest(archive), root / "no")

    def test_defaults_and_missing_authorization(self):
        with patch.object(launch, "scientific", side_effect=AssertionError("default launched")):
            self.assertIn("python", launch.dispatch(Path("."), {}, {"mode": "inspect_environment"}))
            for mode in launch.SCIENTIFIC:
                with self.assertRaisesRegex(PermissionError, "explicit"):
                    launch.dispatch(Path("."), {}, {"mode": mode, "architecture": "unet",
                                                   "run_id": launch.RUN_IDS["unet"], "authorize_training": False})

    def test_resume_and_review_controls(self):
        config = {"mode": "continue_authorized", "coordination": "postgres", "architecture": "unet",
                  "run_id": launch.RUN_IDS["unet"],
                  "authorize_training": True, "full_authorization": launch.RUN_IDS["unet"], "resume_policy": "new",
                  "package_sha256": "test", "approved_gpu": "test", "approved_validation_precision": "fp16",
                  "checkpoint_interval_seconds": 900, "pause_after_epoch": None, "physical_batch_size": 1,
                  "accumulation_steps": 4, "max_epochs": 12,
                  "execution": {"readiness": {gate: "test" for gate in launch.EVIDENCE}, "package_sha256": "test",
                                "approval": "operator", "run_id": launch.RUN_IDS["unet"],
                                "benchmark_review": "test", "precision_review": "test", "initial_epochs": 1,
                                "initial_reviewed": [], "no_feasible_reviewed": []}}
        with self.assertRaisesRegex(PermissionError, "resume_policy"):
            launch.approved_row(config)
        config["resume_policy"] = "required"
        row = launch.approved_row(config)
        self.assertEqual(row["full_execution"]["mode"], "continue")
        config["execution"]["initial_epochs"] = 4
        with self.assertRaisesRegex(PermissionError, "initial review"):
            launch.approved_row(config)

    def test_environment_rejects_unsupported_python(self):
        with patch.object(launch.sys, "version_info", (3, 10)), self.assertRaisesRegex(RuntimeError, "Python"):
            launch.environment(strict=True)

    def test_cache_launcher_forwards_timeout(self):
        settings = {"mode": "prepare_cache", "environment": "local",
                    "drive_project": ".", "local_cache_root": "cache"}
        with (patch.object(launch, "package_tree"), patch.object(cache, "frozen_roles", return_value=({}, {})),
              patch.object(cache, "mask_hashes", return_value={}),
              patch.object(cache, "prepare_cache", return_value={}) as prepare):
            for configured, expected in (({}, 7200), ({"extraction_timeout_seconds": 3600}, 3600)):
                result = launch.dispatch(Path("."), {}, {**settings, **configured})
                self.assertEqual(result["marker"], "ALLOWLIST CACHE VERIFIED")
                self.assertEqual(prepare.call_args.kwargs["extraction_timeout_seconds"], expected)

    def test_allowlisted_extraction_and_owned_cache(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.arange(12, dtype=np.uint8).reshape(3, 4)
            mask = np.zeros_like(image)
            mask[1, 2] = 255
            row = {"image_id": "00000001", "original_split": "train", "image_height": "3", "image_width": "4",
                   "image_dtype": "uint8", "mask_values": "0;255", "mask_foreground_pixels": "1",
                   "pixel_sha256": cache.pilot_data.pixel_digest(image)}
            roles = {"full_train": [row], "full_epoch_selection": []}
            source = root / "source.rar"
            source.write_bytes(b"fake archive transport")
            names = {}
            other_image = np.roll(image, 1, axis=1)
            other = {**row, "image_id": "00010001", "pixel_sha256": cache.pilot_data.pixel_digest(other_image)}
            roles["full_epoch_selection"].append(other)
            for record, pixels in ((row, image), (other, other_image)):
                for field, array in (("image_path", pixels), ("mask_path", mask)):
                    name = f"{field[:-5]}s/train/{record['image_id']}.png"
                    record[field] = (protocol.DATASET_PREFIX / name).as_posix()
                    names[f"IRDST_real/{name}"] = array
            protected = ["IRDST_real/images/train/00000002.png", "IRDST_real/images/test/00000001.png"]
            listing = subprocess.CompletedProcess([], 0, stdout="\n".join([*names, *protected]))
            events, submitted = [], []

            def emit(event, **fields):
                events.append((event, fields))

            def extract(args, **_kwargs):
                allowlist = next(arg[1:] for arg in args if arg.startswith("@"))
                selected = {name.replace(os.sep, "/") for name in Path(allowlist).read_text().splitlines()}
                submitted.append(selected)
                self.assertEqual(len(selected), 2)
                self.assertTrue(selected <= names.keys())
                prefix = next(iter(selected)).split("/")[-1][:5]
                self.assertEqual({arg.replace(os.sep, "/") for arg in args if arg.startswith("-n")},
                                 {f"-nIRDST_real/{kind}/train/{prefix}*.png" for kind in ("images", "masks")})
                for name in selected:
                    path = Path(args[-1]) / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    Image.fromarray(names[name]).save(path)
                process = MagicMock()
                process.__enter__.return_value = process
                process.wait.return_value = process.poll.return_value = 0
                return process

            destination = root / "cache"
            inputs = {"expected_size": source.stat().st_size, "expected_sha": package.digest(source),
                      "extraction_upper": 1024}
            real_popen = subprocess.Popen
            children = []

            def stall(args, **kwargs):
                script = ("from pathlib import Path; import sys, time; "
                          "p = Path(sys.argv[1]) / 'IRDST_real/images/train/00000001.png'; "
                          "p.parent.mkdir(parents=True); p.touch(); time.sleep(30)")
                child = real_popen([sys.executable, "-c", script, args[-1]], **kwargs)
                children.append(child)
                return child

            with (patch.object(cache.subprocess, "run", return_value=listing),
                  patch.object(cache.subprocess, "Popen", side_effect=stall),
                  patch.object(cache, "EXTRACTION_PROGRESS_SECONDS", 0.05)):
                with self.assertRaises(subprocess.TimeoutExpired) as failure:
                    cache.prepare_cache(source, destination, roles, {}, emit, **inputs, extraction_timeout_seconds=2)
            self.assertEqual(failure.exception.timeout, 2)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertTrue(any(event == "cache_extract_progress" and fields["extracted_files"] == 1
                                and fields["elapsed_s"] > 0 and fields["files_per_s"] > 0 for event, fields in events))
            self.assertFalse(destination.exists())
            self.assertFalse(cache.receipt_path(destination).exists())
            self.assertEqual(list(root.glob(".cache-stage-*")), [])

            with (patch.object(cache.subprocess, "run", return_value=listing),
                  patch.object(cache.subprocess, "Popen", side_effect=extract)):
                with self.assertRaisesRegex(ValueError, "frozen archive SHA-256"):
                    cache.prepare_cache(source, destination, roles, {}, emit, **{**inputs, "expected_sha": "0" * 64})
                result = cache.prepare_cache(source, destination, roles, {}, emit, **inputs)
            self.assertFalse(result["reused"])
            self.assertEqual(len(submitted), 2)
            self.assertEqual(set.union(*submitted), names.keys())
            complete = next(fields for event, fields in events if event == "cache_extract_complete")
            self.assertEqual((complete["extracted_files"], complete["total_files"]), (4, 4))
            mask_path = destination / "masks/train/00000001.png"
            cache.verify_prepared_cache(destination, roles, {}, lambda *_a, **_k: None,
                                        source_sha256=package.digest(source))
            changed = np.roll(mask, 1, axis=1)
            Image.fromarray(changed).save(mask_path)
            with self.assertRaisesRegex(ValueError, "mask file"):
                cache.verify_prepared_cache(destination, roles, {}, lambda *_a, **_k: None,
                                            source_sha256=package.digest(source))
            Image.fromarray(mask).save(mask_path)
            with self.assertRaisesRegex(ValueError, "mask file"):
                cache.verify_assets(destination, roles, {row["image_id"]: package.digest(mask_path)[:-1] + "!"},
                                    lambda *_a, **_k: None)
            (destination / "images/train/00000002.png").touch()
            with self.assertRaises(PermissionError):
                cache.verify_assets(destination, roles, {}, lambda *_a, **_k: None)
            with self.assertRaises(PermissionError):
                protocol.authorized_records(roles, "official_test")

    def test_remote_checksum_metadata_and_body_failures(self):
        reference = {"id": "a" * 32, "bytes": 3, "sha256": "9" * 64}
        metadata = {"id": "object", "size": "3", "parents": ["folder"], "sha256Checksum": reference["sha256"],
                    "appProperties": {"e01_run": "run", "generation": reference["id"], "sha256": reference["sha256"]}}
        from unittest.mock import MagicMock

        def response(code, payload, chunks=()):
            fake = MagicMock(status_code=code)
            fake.__enter__.return_value = fake
            fake.json.return_value = payload
            fake.iter_content.return_value = iter(chunks)
            return fake

        with TemporaryDirectory() as temporary:
            destination = Path(temporary) / "checkpoint.pt"
            blobs = DriveBlobs(None, "folder", "run")
            for checksum in (None, "f" * 64):
                with patch.object(blobs, "_request", return_value=response(200, {**metadata, "sha256Checksum": checksum})):
                    with self.assertRaisesRegex(ValueError, "checksum"):
                        blobs.download("object", reference, destination)
            with patch.object(blobs, "_request", side_effect=[response(200, metadata), response(200, {}, [b"ab"])]):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    blobs.download("object", reference, destination)
