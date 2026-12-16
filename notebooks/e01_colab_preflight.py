"""Bounded synthetic acceptance, isolated from all scientific run paths."""

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import e01_colab_manual as manual
from e01_colab_launch import AttemptLog, Budget, ManualAttempt, ManualBudget, RUN_IDS, credentials, environment, runtime_id
from e01_colab_registry import OwnershipLost, Registry
from e01_colab_remote import DriveBlobs, LeaseGuard, RemoteCheckpoints, RemoteGenerations
from e01_full_protocol import POLICY, fingerprint


class IntegrationStop(RuntimeError):
    pass


def threshold_probe():
    import torch

    model = torch.nn.Linear(1, 1).cuda().eval()
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.zero_()
        thresholds = torch.tensor([t for t in POLICY["selection"]["thresholds"] if t > 0.95], device="cuda")
        logits = torch.logit(thresholds)
        inputs = (logits[:, None] + torch.tensor([-0.003, 0, 0.003], device="cuda")).reshape(-1, 1)
        saved = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32
        try:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            fp32 = model(inputs).float().sigmoid()
            with torch.autocast("cuda", dtype=torch.float16):
                fp16 = model(inputs).float().sigmoid()
        finally:
            torch.set_float32_matmul_precision(saved[0])
            torch.backends.cuda.matmul.allow_tf32 = saved[1]
        if not (fp16.isfinite().all() and fp32.isfinite().all()) or (fp16 - fp32).abs().max().item() > 1e-3:
            raise RuntimeError("Synthetic FP16/FP32 high-threshold drift exceeds the preflight bound.")
        return {str(float(f"{t.item():.4f}")): int(((fp16 >= t) != (fp32 >= t)).sum().item())
                for t in thresholds}


def synthetic(project, *, use_cuda=False):
    info = environment(gpu=use_cuda, strict=use_cuda)
    child_env = {**os.environ, "IRSTD_SYNTHETIC_CUDA": "1" if use_cuda else "0",
                 "IRSTD_DIAGNOSTIC_TEST_DEVICE": "cuda" if use_cuda else "cpu",
                 "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0") if use_cuda else "-1",
                 "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, "-B", str(Path(__file__)), "--fixture", str(project),
                             "cuda" if use_cuda else "cpu"], cwd=project, env=child_env, timeout=180,
                            stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="", flush=True)
    result.check_returncode()
    updates = int(next(line.split("=")[1] for line in result.stdout.splitlines()
                       if line.startswith("SYNTHETIC_UPDATES=")))
    return {"marker": "SYNTHETIC PREFLIGHT PASS", "runtime": info, "linux_fork": sys.platform == "linux",
            "cuda_tested": use_cuda, "threshold_crossings": threshold_probe() if use_cuda else None,
            "synthetic_optimizer_updates": updates, "scientific_optimizer_updates": 0}


def fixture_tests(project, use_cuda):
    import unittest

    fixture = _fixture(project)
    tests = [fixture.FullInterruptionTests("test_prefetch_replays_only_unconsumed_windows")]
    if use_cuda:
        from test_training_diagnostics import DiagnosticsChecks

        tests.extend([fixture.FullInterruptionTests("test_bounded_cuda_amp_state_roundtrip"),
                      DiagnosticsChecks("test_cuda_memory_failure_falls_back_to_cpu")])
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(tests))
    print(f"SYNTHETIC_UPDATES={fixture.SYNTHETIC_UPDATES}")
    return 0 if result.wasSuccessful() and not result.skipped else 1


def _fixture(project):
    # The packaged fixture invokes the production engine on a tiny array data source.
    tests = str(Path(project) / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import test_e01_full_training as fixture

    fixture.torch.set_num_threads(1)
    return fixture


def _emit(event, **fields):
    print(event, json.dumps(fields, sort_keys=True), flush=True)


def mounted(project, settings):
    action = settings["integration_action"]
    if action not in {"inspect", "seed", "recover"}:
        raise ValueError("Manual integration actions are inspect, seed, and recover.")
    run_id = manual.integration_id(settings["integration_run_id"])
    root = Path(settings["persistent_output_root"]) / "integration"
    run = root / run_id
    if action == "inspect":
        pointer = run / "manual" / "last_attempt.json"
        return {"marker": "MANUAL INTEGRATION INSPECTED", "last_attempt":
                manual.read_record(pointer) if pointer.is_file() else None, "scientific_optimizer_updates": 0}
    environment(strict=settings.get("environment", "Colab") == "Colab")
    root.mkdir(exist_ok=True)
    new = action == "seed"
    attempt = uuid.uuid4().hex
    base = {"run_id": run_id, "architecture": "synthetic", "attempt": attempt,
            "worker": f"pid-{os.getpid()}", "runtime": runtime_id()}
    clock = [0.0]
    plan = {"run_id": run_id, "approval": "disposable CPU acceptance", "balance_evidence": "synthetic",
            "approved_run_millicu": 5, "remaining_run_millicu": 5, "attempt_millicu": 5, "cu_per_hour": 2.0,
            "rate_source": "user_entered", "rate_evidence": "synthetic clock", "pause_reserve_seconds": 1}
    budget = ManualBudget(plan, run_id, 0.0, clock=lambda: clock[0])
    with manual.attempt_paths(Path(settings["local_work_root"]), run, base, new=new,
                              confirmation=settings.get("manual_resume"), approval=plan["approval"], budget=plan) as paths:
        fixture = _fixture(project)
        before = fixture.SYNTHETIC_UPDATES
        local, remote = paths
        candidate = fixture.SyntheticRun(local / "fixture", initial=1)
        with AttemptLog(local / "events.jsonl", remote / "events.jsonl", base) as log:
            managed = ManualAttempt(remote, log, budget)

            def emit(event, **fields):
                candidate.emit(event, **fields)
                log.emit(event, **fields)

            store = manual.MountedCheckpoints(candidate.directory, run / "manual/checkpoints", candidate.identity, emit)
            candidate.run.store = candidate.store = store
            candidate.run.pause_request = managed.pause_request
            if new:
                def observe(window, updated):
                    candidate.observe_window(window, updated)
                    if candidate.run.cursor["samples"] == 8:
                        clock[0] = budget.limit

                candidate.run.window_observer = observe
            else:
                saved = store.open(new=False)
                if (saved["cursor"]["samples"], saved["global_optimizer_step"]) != (8, 2):
                    raise ValueError("The latest disposable seed could not be recovered from the replacement runtime.")
                # Damage only the disposable payload after this runtime has verified the original bytes.
                payload = store.backend.payload(store.source)
                content = bytearray(payload.read_bytes())
                content[0] ^= 1
                payload.write_bytes(content)
                candidate.events.clear()
            result = candidate.fit(fixture.execution(1, mode="initial" if new else "continue"), new=new)
            if new:
                if (result["status"], result["reason"], result["samples"], result["global_optimizer_step"]) != (
                    "Paused", budget.pause(), 8, 2
                ):
                    raise AssertionError("The disposable run did not pause at its approved optimizer boundary.")
                marker = "MANUAL CPU SEED PAUSED"
            else:
                source = next(event for event in candidate.events if event["event"] == "resume")
                if (source["samples"], source["optimizer_step"], source["rollback"],
                        result["completed_epoch"], result["global_optimizer_step"]) != (4, 1, True, 1, 3):
                    raise AssertionError("The disposable run did not recover from the preceding checkpoint.")
                if not any(event["event"] == "checkpoint_rejected" and "SHA-256" in event["reason"]
                           for event in candidate.events):
                    raise AssertionError("The damaged disposable checkpoint was not rejected by SHA-256.")
                marker = "MANUAL CPU REPLACEMENT PASS"
            managed.finish(result, candidate.output)
        if '"event":"mounted_status_verified"' not in (remote / "events.jsonl").read_text(encoding="utf-8"):
            raise OSError("Could not read back the final disposable attempt log from the mount.")
    return {"marker": marker, **base, "checkpoint": result["checkpoint"], "status": result["status"],
            "samples": result["samples"], "global_optimizer_step": result["global_optimizer_step"],
            "synthetic_optimizer_updates": fixture.SYNTHETIC_UPDATES - before, "scientific_optimizer_updates": 0}


def _summary(state):
    return {"sequence": state["sequence"], "checkpoint_slots": len(state["records"]),
            "remote_objects": len(state["objects"]), "uuid": state["uuid"],
            "status": state["status"].get("status"),
            "lease": {key: value for key, value in state["lease"].items() if key != "token"},
            "server_attempts": [{"attempt": attempt, "acquired_at": data["acquired_at"],
                                 "released_at": data.get("released_at"), "runtime": data["runtime"]}
                                for attempt, data in state["attempts"].items()]}


def remote(project, settings, dsn, drive_auth_json=None):
    action, run_id = settings["integration_action"], settings["integration_run_id"]
    if action not in {"inspect", "seed", "duplicate", "recover", "parallel", "faults", "budget_pause"}:
        raise ValueError("Use inspect, seed, duplicate, recover, parallel, faults, or budget_pause.")
    if not run_id.startswith("synthetic-"):
        raise PermissionError("Remote integration requires a disposable synthetic-* run ID.")
    if action != "inspect":
        Path(settings["local_work_root"]).mkdir(parents=True, exist_ok=True)
    rows, session = credentials(dsn, drive_auth_json)
    try:
        registry = Registry(rows, "integration", run_id, lease_seconds=settings.get("integration_lease_seconds", 120))
        state = registry.read()
        if action == "inspect":
            return {"marker": "REGISTRY INSPECTED", **(_summary(state) if state else {"status": "absent"})}
        if action == "faults":
            return fault_acceptance(registry, session, project, settings)
        if action == "budget_pause":
            return budget_acceptance(registry, session, project, settings)
        return replacement_acceptance(registry, session, project, settings, action, state)
    finally:
        session.close()


def replacement_acceptance(registry, session, project, settings, action, previous):
    fixture = _fixture(project)
    before = fixture.SYNTHETIC_UPDATES
    blobs = DriveBlobs(session, settings["drive_generations_folder_id"], fingerprint(registry.key))
    blobs.check_folder(("generations", registry.run_id, "integration", "E01", "IRSTD-Full", "IRSTD-Research"))
    # A boot ID persists only within the active Linux VM.
    runtime = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    recovering = action == "recover"
    if recovering and previous["lease"]["runtime"] == runtime:
        raise PermissionError("Replace the seed runtime with an independent VM before recovery.")
    attempt = uuid.uuid4().hex
    with TemporaryDirectory(prefix="e01-integration-", dir=settings["local_work_root"]) as temporary:
        scratch = Path(temporary)

        def stop(run, event, fields):
            if action == "seed" and event == "checkpoint_verified" and fields["sequence"] == 2:
                raise IntegrationStop("Simulated VM loss immediately after a committed accumulation window.")
            if action == "parallel" and event == "checkpoint_verified" and fields["sequence"] == 1:
                time.sleep(10)  # Make the manual overlap observable in the initial checkpoint timestamps.

        candidate = fixture.SyntheticRun(scratch / "remote", initial=1, on_event=stop)
        identity = {"checkpoint_identity_sha256": fingerprint(candidate.identity), "drive_folder": blobs.folder}
        acquire = dict(identity=identity, runtime=runtime, worker=f"pid-{os.getpid()}", attempt=attempt,
                       mode="continue" if recovering else "initial", takeover=settings.get("takeover"),
                       approval="bounded-synthetic-acceptance")
        if action == "duplicate":
            lease = previous.get("lease", {})
            with registry.rows.transaction() as connection:
                now = registry.rows.time(connection)
            if not lease or lease.get("released") or lease["expires_at"] <= now:
                raise RuntimeError("Start the seed worker before the duplicate test.")
            try:
                registry.acquire(**acquire)
            except OwnershipLost:
                return {"marker": "DUPLICATE OWNER REJECTED", "run_id": registry.run_id}
            registry.release()
            raise AssertionError("Duplicate execution acquired ownership.")
        if action == "seed" and previous:
            raise PermissionError("Use a new synthetic run ID for seed.")
        old = None
        if recovering:
            old = Registry(registry.rows, "integration", registry.run_id)
            old.owner = {key: previous["lease"][key] for key in ("runtime", "worker", "attempt", "generation", "token")}
        registry.acquire(**acquire)
        backend = RemoteGenerations(candidate.directory, registry, blobs, _emit)

        def checkpoint_event(event, **fields):
            if event in {"remote_readback_verified", "resume", "checkpoint_rejected", "checkpoint_rotation"}:
                _emit(event, **fields)
            candidate.emit(event, **fields)

        store = RemoteCheckpoints(candidate.directory, candidate.identity, checkpoint_event, backend=backend)
        candidate.store = candidate.run.store = store
        release = True
        try:
            if recovering:
                prior_record = previous["records"][str(previous["sequence"] % 2)]
                try:
                    old.publish(prior_record)
                except OwnershipLost:
                    _emit("STALE OWNER PUBLICATION REJECTED")
                else:
                    raise AssertionError("A stale owner passed the publication fence.")
            try:
                result = candidate.fit(fixture.execution(1, mode="continue" if recovering else "initial"),
                                       new=not recovering)
            except IntegrationStop:
                saved = candidate.snapshot()
                assert (saved["cursor"]["samples"], saved["global_optimizer_step"]) == (4, 1)
                release = False
                return {"marker": "SEED CHECKPOINT COMMITTED", "run_id": registry.run_id, "samples": 4,
                        "global_optimizer_step": 1, "synthetic_optimizer_updates": fixture.SYNTHETIC_UPDATES - before,
                        **_summary(registry.read())}
            if recovering:
                baseline = fixture.SyntheticRun(scratch / "baseline", initial=1)
                baseline.fit()
                saved, expected = candidate.snapshot(), baseline.snapshot()
                for key in ("model", "optimizer", "scheduler", "scaler", "rng", "plan", "progress",
                            "global_optimizer_step", "optimizer_attempts", "overflow_total"):
                    fixture.assert_equal(saved[key], expected[key])
                fixture.assert_equal(fixture.scientific_history(saved["history"]),
                                     fixture.scientific_history(expected["history"]))
                assert candidate.consumed == baseline.consumed[4:]
                resume = next(event for event in candidate.events if event["event"] == "resume")
                assert (resume["samples"], resume["optimizer_step"], result["global_optimizer_step"]) == (4, 1, 3)
            if action == "parallel":
                candidate.run.config = {**candidate.run.config, "max_epochs": 1}
                result = candidate.fit(fixture.execution(1, mode="continue", reviewed=(1,)),
                                       new=False, finalize_only=True)
                assert result["status"] == "Completed" and result["global_optimizer_step"] == 3
            registry.mark_status(result)
            return {"marker": "REPLACEMENT VM RECOVERY PASS" if recovering else "DISTINCT RUN PASS",
                    "run_id": registry.run_id, "runtime": runtime, "syn_updates_this_runtime": fixture.SYNTHETIC_UPDATES - before,
                    **_summary(registry.read())}
        finally:
            if release:
                registry.release()


def fault_acceptance(registry, session, project, settings):
    """Exercise real SQL and Drive through deliberately interrupted disposable operations."""
    from unittest.mock import patch

    fixture = _fixture(project)
    before = fixture.SYNTHETIC_UPDATES
    blobs = DriveBlobs(session, settings["drive_generations_folder_id"], fingerprint(registry.key))
    blobs.check_folder(("generations", registry.run_id, "integration", "E01", "IRSTD-Full", "IRSTD-Research"))
    if registry.read():
        raise PermissionError("Fault acceptance requires a new synthetic run ID.")
    with TemporaryDirectory(prefix="e01-faults-", dir=settings["local_work_root"]) as temporary:
        path = Path(temporary)
        candidate = fixture.SyntheticRun(path / "first", initial=1)
        identity = {"checkpoint_identity_sha256": fingerprint(candidate.identity), "drive_folder": blobs.folder}
        worker = {"runtime": socket.gethostname(), "worker": str(os.getpid()), "approval": "bounded-fault-acceptance"}
        registry.acquire(identity=identity, attempt=uuid.uuid4().hex, mode="initial", **worker)
        acquired = True

        def store_for(run):
            backend = RemoteGenerations(run.directory, registry, blobs, _emit)
            store = RemoteCheckpoints(run.directory, run.identity, run.emit, backend=backend)
            run.run.store = run.store = store
            return store

        store = store_for(candidate)

        def cut(run, event, fields):
            if event == "checkpoint_verified" and fields["sequence"] == 1:
                raise IntegrationStop()

        candidate.on_event = cut
        try:
            try:
                candidate.fit()
            except IntegrationStop:
                pass
            else:
                raise AssertionError("Initial interruption was not injected.")
            base = registry.read()["sequence"]
            for method, failure in ((blobs.upload, "upload"), (blobs.download, "read_back"), (registry.publish, "publish")):
                owner = getattr(method, "__self__")
                with patch.object(owner, method.__name__, side_effect=OSError(f"injected_{failure}")):
                    try:
                        candidate.run.save()
                    except OSError as error:
                        assert str(error) == f"injected_{failure}"
                    else:
                        raise AssertionError(f"Fault did not stop {failure}.")
                assert registry.read()["sequence"] == base

            def lost_ack(record):
                publish(record)
                raise OSError("injected_lost_ack")

            publish = registry.publish
            with patch.object(registry, "publish", side_effect=lost_ack), patch.object(
                    blobs, "remove", side_effect=OSError("injected_interrupted_rotation")):
                candidate.run.save()
            assert registry.read()["sequence"] == base + 1
            item = registry.read()["objects"][store.source["id"]]
            # Corruption/missing payload is deliberately represented by removing only this disposable object.
            blobs.remove(item["object_id"], store.source["id"])
            registry.release()
            acquired = False
            registry.acquire(identity=identity, attempt=uuid.uuid4().hex, mode="continue", **worker)
            acquired = True
            recovered = fixture.SyntheticRun(path / "replacement", initial=1)
            store_for(recovered)
            result = recovered.fit(fixture.execution(1, mode="continue"), new=False)
            report = next(event for event in recovered.events if event["event"] == "resume")
            assert report["rollback"] and report["sequence"] == base
            registry.mark_status(result)
            return {"marker": "REMOTE FAULT ACCEPTANCE PASS", "synthetic_optimizer_updates": fixture.SYNTHETIC_UPDATES - before,
                    "scientific_optimizer_updates": 0, **_summary(registry.read())}
        finally:
            if acquired:
                registry.release()


def budget_acceptance(registry, session, project, settings):
    fixture = _fixture(project)
    previous_updates = fixture.SYNTHETIC_UPDATES
    blobs = DriveBlobs(session, settings["drive_generations_folder_id"], fingerprint(registry.key))
    blobs.check_folder(("generations", registry.run_id, "integration", "E01", "IRSTD-Full", "IRSTD-Research"))
    if registry.read():
        raise PermissionError("Budget acceptance requires a new synthetic run ID.")
    integration_root = Path(settings["persistent_output_root"]) / "integration" / registry.run_id
    logs = integration_root / "attempts"
    logs.mkdir(exist_ok=True)
    runtime = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    clock = [0.0]
    plan = {"slate": {"revision": "fixture", "previous_revision": None, "reconciliation": None,
                      "approval": "fixture", "total_millicu": 20, "reserve_millicu": 2,
                      "allocations_millicu": dict.fromkeys(RUN_IDS.values(), 5)},
            "attempt_millicu": 5, "cu_per_hour": 2.0, "rate_source": "user_entered",
            "rate_evidence": "synthetic clock", "pause_reserve_seconds": 1}
    budget = Budget(plan, RUN_IDS["unet"], 0.0, clock=lambda: clock[0])
    with TemporaryDirectory(prefix="e01-budget-", dir=settings["local_work_root"]) as temporary:
        work = Path(temporary)
        for mode in ("initial", "continue"):
            attempt = uuid.uuid4().hex
            log_path = logs / f"{attempt}.jsonl"
            candidate = fixture.SyntheticRun(work / mode, initial=1)
            identity = {"checkpoint_identity_sha256": fingerprint(candidate.identity), "drive_folder": blobs.folder}
            registry.acquire(identity=identity, runtime=runtime, worker=str(os.getpid()), attempt=attempt,
                             mode=mode, approval="bounded-budget-acceptance")
            base = {"run_id": registry.run_id, "architecture": "synthetic", "runtime": runtime, "attempt": attempt}
            with AttemptLog(work / f"{attempt}.jsonl", log_path, base) as log, LeaseGuard(registry, log.emit) as guard:
                backend = RemoteGenerations(candidate.directory, registry, blobs, log.emit)

                def emit(event, **fields):
                    candidate.emit(event, **fields)
                    log.emit(event, **fields)

                store = RemoteCheckpoints(candidate.directory, candidate.identity, emit,
                                          backend=backend, check_owner=guard.check)
                candidate.run.store = candidate.store = store

                def observe(window, updated):
                    candidate.observe_window(window, updated)
                    if mode == "initial":
                        clock[0] = budget.limit

                candidate.run.window_observer = observe
                if mode == "initial":
                    candidate.run.pause_request = budget.pause
                result = candidate.fit(fixture.execution(1, mode=mode), new=mode == "initial")
                if mode == "initial":
                    assert result["status"] == "Paused" and result["reason"] == budget.pause()
                    assert result["samples"] == 4 and result["global_optimizer_step"] == 1
                else:
                    resume = next(event for event in candidate.events if event["event"] == "resume")
                    assert resume["samples"] == 4 and result["global_optimizer_step"] == 3
                registry.mark_status(result)
                log.emit("remote_status_committed", status=result["status"], reason=result["reason"])
            if '"event":"remote_status_committed"' not in log_path.read_text(encoding="utf-8"):
                raise OSError("The disposable attempt log could not be read from Drive.")
            assert registry.read()["lease"]["released"]
    return {"marker": "BUDGET PAUSE AND RESUME PASS", "synthetic_optimizer_updates":
            fixture.SYNTHETIC_UPDATES - previous_updates, "scientific_optimizer_updates": 0,
            **_summary(registry.read())}


if __name__ == "__main__" and sys.argv[1:2] == ["--fixture"]:
    raise SystemExit(fixture_tests(Path(sys.argv[2]).resolve(), sys.argv[3] == "cuda"))
