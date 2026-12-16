"""Acceptance fixtures for the packaged DNANet G18 Colab worker."""

import ast
import hashlib
import json
import sys
from types import ModuleType
from zipfile import ZipFile

import nbformat
import pytest
import torch

import test_e01_full_training as fixture
from test_drive_conditional import FakeDrive

PACKAGING = fixture.PROJECT / "outputs/full_training_preparation/colab_packaging"
PACKAGE = PACKAGING / "v1.3.3-dnanet-g18/e01-dnanet-g18-universal-v1.3.3.zip"
sys.path.insert(0, str(fixture.PROJECT / "packaging"))
import DNANet_G18_Precision_Recovery as recovery


def test_notebook_and_package_hashes():
    notebook = fixture.PROJECT / "notebooks/26_DNANet_Full_Training_Colab_v1.1.1.ipynb"
    document = nbformat.read(notebook, as_version=4)
    nbformat.validate(document)
    settings = {}
    for cell in document.cells:
        if cell.cell_type == "code":
            for node in ast.parse(cell.source).body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.Constant):
                        settings[node.targets[0].id] = node.value.value
    if not PACKAGE.exists() or not (fixture.PROJECT / "fixtures/e06-drive-writer-v1.4.3.zip").exists():
        pytest.skip("Authorized integration packages required")
    package_sha = hashlib.sha256(PACKAGE.read_bytes()).hexdigest()
    assert settings["MODE"] == "inspect_environment" and settings["CONTINUATION_APPROVAL"] is None
    assert settings["OPERATIONS_SHA"] == package_sha == PACKAGE.with_suffix(".zip.sha256").read_text().split()[0]
    original = PACKAGING / "v1.1.1" / settings["SCIENTIFIC_NAME"]
    assert hashlib.sha256(original.read_bytes()).hexdigest() == settings["SCIENTIFIC_SHA"]
    with ZipFile(PACKAGE) as archive:
        manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        assert set(archive.namelist()) == set(manifest["files"]) | {"PACKAGE_MANIFEST.json"}
        for name, record in manifest["files"].items():
            raw = archive.read(name)
            assert record == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            if name.endswith(".py"):
                compile(raw, name, "exec")
        assert archive.read("DNANet_G18_Precision_Recovery.py") == recovery.Path(recovery.__file__).read_bytes()
        source = fixture.PROJECT / "fixtures/e06-drive-writer-v1.4.3.zip"
        with ZipFile(source) as upstream:
            assert archive.read("drive_conditional.py") == upstream.read("drive_conditional.py")


@pytest.mark.parametrize("name,cc,gib,expected,precision", [
    ("NVIDIA L4", (8, 9), 22, "l4", "bf16"),
    ("NVIDIA A100-SXM4-40GB", (8, 0), 39.5, "a100-40gb", "bf16"),
    ("NVIDIA A100 80GB PCIe", (8, 0), 79, "a100-80gb", "bf16"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), 95, "g4", "bf16"),
    ("Tesla T4", (7, 5), 15, "t4", "fp32"),
])
def test_gpu_selection(name, cc, gib, expected, precision):
    profile = recovery.gpu_profile({"gpu": name, "capability": cc, "total_vram_bytes": gib * 1024**3})
    assert profile == expected
    assert recovery.select_precision(profile, cc >= (8, 0), "T4-only fixture approval") == precision


def test_no_emulated_bf16_or_fp16_fallback():
    for device, approval in (("t4", None), ("l4", "approval from another profile")):
        with pytest.raises(PermissionError, match="Native BF16 is unavailable"):
            recovery.select_precision(device, False, approval)
    with pytest.raises(ValueError, match="memory profile"):
        recovery.gpu_profile({"gpu": "NVIDIA A100-SXM4-40GB", "capability": (8, 0),
                              "total_vram_bytes": 80 * 1024**3})


def test_resume_forecast_counts_val_and_avoids_double_charging_post_train():
    state = {"epoch": 2, "completed_epoch": 1, "phase": "train", "cursor": {"samples": recovery.FIRST}}
    result = {"train_fps": 4, "validation_fps": 8, "checkpoint_seconds": [8, 9]}
    rows = recovery.forecast(state, result, 5, interval=900, seed_checkpoint=True)
    assert [row["target"] for row in rows] == [5, 8, 12]
    assert rows[-1]["train_images"] == 11 * 27038 - 24564
    assert rows[-1]["validation_images"] == 11 * 3020
    assert rows[-1]["estimated_cu"] == pytest.approx(rows[-1]["estimated_hours"] * 5)
    assert recovery.forecast(state, result, None, interval=900)[0]["estimated_cu"] is None
    state.update(phase="post_train", cursor={"samples": 27038})
    post = recovery.forecast(state, result, 5, interval=900)[0]
    assert post["train_images"] == 3 * 27038 and post["validation_images"] == 4 * 3020
    state.update(phase="epoch_complete", epoch=5, completed_epoch=5)
    assert recovery.forecast(state, result, 5, interval=900)[0]["estimated_hours"] == 0


@pytest.fixture
def packaged_drive(monkeypatch):
    adapter = ModuleType("drive_conditional_e06")
    with ZipFile(PACKAGE) as archive:
        exec(compile(archive.read("drive_conditional.py"), "packaged_drive", "exec"), adapter.__dict__)
    monkeypatch.setattr(recovery.production, "ConditionalDriveFile", adapter.ConditionalDriveFile)
    monkeypatch.setattr(recovery.production, "verify_disposable_drive", adapter.verify_disposable_drive)
    monkeypatch.setattr(recovery, "DriveWriteError", adapter.DriveWriteError)
    return adapter


def test_packaged_fence_retries_quota_and_protects_checkpoint_watermark(packaged_drive):
    production = recovery.production
    http = FakeDrive(production.NOTEBOOK_IDS["dnanet"])
    base = production.DriveWriter(http, http.target, diagnostic=lambda row: None)
    etag, properties, _ = base.read()
    fixed = {production.WRITER_KEY: "historical:released", production.HEAD_KEY: "historical-head"}
    base.update(etag, properties, fixed, operation="fixture_setup")
    delays = []
    writer = recovery.BranchWriter(http, fixed, "bf16", diagnostic=lambda row: None,
                                   sleep=delays.append, jitter=lambda low, high: high)
    writer.probe()
    assert len(http.deleted) == 1
    writer.expected = None, None
    errors = {"error": {"errors": [{"reason": "userRateLimitExceeded"}]}}
    http.patch_faults.extend([
        lambda _: http.Response(403, errors),
        lambda _: http.Response(429, headers={"Retry-After": "2"}),
    ])
    attempt = {"attempt": "a" * 32, "runtime": "fixture-vm", "run_id": recovery.RUN}
    writer.claim(attempt, None, None, new=True)
    assert delays == [0.5, 2]
    writer.checkpoint({"sequence": 19, "id": "b" * 32}, "c" * 32)
    alternate = recovery.BranchWriter(http, fixed, "fp32", diagnostic=lambda row: None)
    with pytest.raises(RuntimeError, match="alternate precision"):
        alternate.read()
    writer.release()
    _, _, public = base.read()
    assert all(public[key] == value for key, value in fixed.items())
    writer.expected = None, None
    with pytest.raises(RuntimeError, match="changed after acceptance"):
        writer.claim(attempt, None, attempt, new=False)
    assert public[writer.keys[production.HEAD_KEY]].startswith("19:")


def test_packaged_read_backoff_obeys_deadline(packaged_drive):
    http = FakeDrive()
    adapter = packaged_drive.ConditionalDriveFile(http, http.target, diagnostic=lambda row: None,
                                                  clock=lambda: 1.0, deadline=3.0,
                                                  sleep=lambda _: pytest.fail("sleep exceeded deadline"))
    http.get_faults.append(http.Response(429, headers={"Retry-After": "2"}))
    with pytest.raises(packaged_drive.DriveWriteError, match="retry_deadline"):
        adapter.read()


def test_writer_poll_retries_quota_burst_and_still_checks_fresh_before_publish(packaged_drive, monkeypatch):
    http = FakeDrive(recovery.production.NOTEBOOK_IDS["dnanet"])
    calls, delays, clock = [], [], [10.0]
    get = http.get

    def counted(*args, **kwargs):
        calls.append(clock[0])
        return get(*args, **kwargs)

    def sleep(seconds):
        delays.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(http, "get", counted)
    writer = recovery.BranchWriter(http, {}, "bf16", diagnostic=lambda row: None,
                                  clock=lambda: clock[0], sleep=sleep, jitter=lambda low, high: high)
    writer.capability_verified = True
    writer.claim({"attempt": "a" * 32}, None, None, new=True)
    calls.clear()
    for second in (11, 25, 40, 55, 69):
        clock[0] = second
        writer.check()
    assert calls == []
    clock[0] = 70
    denied = http.Response(403, {"error": {"errors": [{"reason": "rateLimitExceeded"}]}})
    http.get_faults.extend([denied] * 5 + [http.Response(429, headers={"Retry-After": "10"})])
    assert writer.check() is not None
    assert delays == [0.5, 1, 2, 4, 8, 16]
    assert len(calls) == 7 and writer.pause_reason is None
    key = writer.keys[recovery.production.WRITER_KEY]
    http.objects[http.target]["properties"] = [{"key": key, "value": f"{'b' * 32}:held", "visibility": "PUBLIC"}]
    archive = recovery.PreservingArchive(recovery.Path("unused"), recovery.Path("unused"), writer)
    with pytest.raises(PermissionError, match="writer and watermark"):
        archive.publish({"sequence": 50})
    assert len(calls) == 8  # Fresh owner lookup despite the successful poll immediately before publication.


def test_retry_never_replays_checkpoint_patch_under_another_writer(packaged_drive):
    transport = recovery.production
    http = FakeDrive(transport.NOTEBOOK_IDS["dnanet"])
    writer = recovery.BranchWriter(http, {}, "bf16", diagnostic=lambda row: None, sleep=lambda _: None)
    writer.capability_verified = True
    writer.claim({"attempt": "a" * 32}, None, None, new=True)

    def quota_and_replace(_):
        owner = http.objects[http.target]["properties"][0]
        owner["value"] = f"{'b' * 32}:held"
        return http.Response(429)

    http.patch_faults.append(quota_and_replace)
    with pytest.raises(PermissionError, match="writer or watermark changed"):
        writer.checkpoint({"sequence": 50, "id": "c" * 32}, "d" * 32)
    assert len(http.patches) == 2
    assert writer.head is None


def test_exhausted_control_poll_requests_graceful_pause_but_forced_read_stays_fail_closed(packaged_drive):
    http = FakeDrive(recovery.production.NOTEBOOK_IDS["dnanet"])
    clock = [0.0]
    writer = recovery.BranchWriter(http, {}, "bf16", diagnostic=lambda row: None,
                                   clock=lambda: clock[0], poll_deadline=61, deadline=240, sleep=lambda _: None)
    writer.capability_verified = True
    writer.claim({"attempt": "a" * 32}, None, None, new=True)
    clock[0] = 60
    http.get_faults.append(http.Response(429, headers={"Retry-After": "10"}))
    assert writer.check() is None
    assert writer.pause_reason == "drive_ownership_read_retry_exhausted"
    http.get_faults.extend([http.Response(429)] * recovery.DRIVE_RETRIES["attempts"])
    with pytest.raises(packaged_drive.DriveWriteError, match="transient_backend_failure"):
        writer.check(force=True)
    assert writer.check(force=True) is not None  # Recovered transport can fence the final checkpoint.


@pytest.mark.parametrize("deadline,reason", [(None, "compute_unit_estimate_reached_safety_reserve"),
                                              (2000, "session_time_reached_safety_reserve")])
def test_only_confirmed_session_or_campaign_budget_sets_the_stop(deadline, reason, tmp_path):
    clock = [1000.0]
    plan = {"run_id": recovery.RUN, "approved_run_millicu": 110000, "remaining_run_millicu": 57100,
            "attempt_millicu": 57100, "cu_per_hour": 2.73, "pause_reserve_seconds": 180,
            "approval": "operator approval", "rate_evidence": "quota", "balance_evidence": "current balance",
            "rate_source": "user_entered"}
    budget = recovery.launch.ManualBudget(plan, recovery.RUN, clock[0], clock=lambda: clock[0])
    stop_file = tmp_path / "safe-pause.request"
    writer = ModuleType("writer")
    writer.pause_reason = None
    hard, soft = recovery.continuation_limits(deadline, budget, now=clock[0])
    assert hard == (deadline if deadline is not None else budget.started + budget.limit)
    assert soft == hard - 180
    clock[0] = soft - 1
    assert recovery.pause_reason(deadline, budget, writer, stop_file, now=clock[0]) is None
    clock[0] = soft
    assert recovery.pause_reason(deadline, budget, writer, stop_file, now=clock[0]) == reason
    stop_file.touch()
    assert recovery.pause_reason(deadline, budget, writer, stop_file, now=clock[0]) == "operator_requested_safe_stop"


def test_precision_recovery_exact_restore_and_corruption_rollback(tmp_path, monkeypatch, packaged_drive):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    torch.set_num_threads(1)
    original = fixture.SyntheticRun(tmp_path / "original", initial=1, batch=1, accumulation=4)
    original.fit(fixture.execution(1, cap=1))
    original.run.pause_request = lambda: (
        "fixture-cut" if original.run.state["phase"] == "train" and original.run.cursor["samples"] == 4 else None)
    original.fit(fixture.execution(1, mode="continue", reviewed=(1,), cap=3), new=False)
    reader, saved = original.store, original.snapshot()
    assert saved["cursor"]["samples"] == 4 and saved["completed_epoch"] == 1
    monkeypatch.setattr(recovery, "G18", reader.source["id"])
    mounted = tmp_path / "branch"
    (mounted / "manual").mkdir(parents=True)
    http = FakeDrive(recovery.production.NOTEBOOK_IDS["dnanet"])
    writer = recovery.BranchWriter(http, {}, "bf16", diagnostic=lambda row: None)
    writer.probe()
    writer.claim({"attempt": "a" * 32, "runtime": "fixture-vm", "run_id": recovery.RUN}, None, None, new=True)
    runtime = {"cuda_devices": [["NVIDIA L4", [8, 9]]]}
    settings = {"head": reader.source, "gpu": "l4", "runtime": runtime, "precision": "bf16"}
    target = fixture.SyntheticRun(tmp_path / "target", initial=1, batch=1, accumulation=4)
    target.run.scaler = torch.amp.GradScaler("cpu", enabled=False)
    identity = reader.identity | {"dnanet_precision_transition": {"train_precision": "bf16"}}
    store = recovery.PrecisionCheckpoints(target.directory, mounted, reader, identity, writer, settings, {})
    target.run.store = store
    store.open(new=False, verify_state=lambda state: recovery.restore_exact(target.run, state))
    seed = store.source
    assert store.load(seed)["parent"]["id"] == reader.source["id"]
    next_ref = target.run.save()
    assert store.load(next_ref)["history"] == saved["history"]
    store.backend.payload(next_ref).write_bytes(b"broken")
    settings = settings | {"head": seed, "gpu": "t4", "precision": "fp32",
                           "runtime": {"cuda_devices": [["Tesla T4", [7, 5]]]}}
    replacement = fixture.SyntheticRun(tmp_path / "replacement", initial=1, batch=1, accumulation=4)
    replacement.run.scaler = torch.amp.GradScaler("cpu", enabled=False)
    rolled_back = recovery.PrecisionCheckpoints(replacement.directory, mounted, reader, identity, writer, settings, {})
    replacement.run.store = rolled_back
    rolled_back.open(new=False, verify_state=lambda state: recovery.restore_exact(replacement.run, state))
    assert rolled_back.source == seed and replacement.run.cursor["samples"] == 4
    replacement.run.save()
    latest = rolled_back.load(rolled_back.source)
    assert latest["e01_operational_gpu"] == "t4" and latest["dnanet_train_precision"] == "fp32"
    assert latest["history"] == saved["history"] and latest["parent"]["id"] == seed["id"]
    writer.release()


def test_frozen_replay_and_validation_cover_native_shapes(tmp_path, monkeypatch):
    roles, _ = recovery.cache.frozen_roles(fixture.PROJECT)
    train = roles["full_train"]
    plan = recovery.full.epoch_plan(len(train), 2026, 2)
    shapes = recovery.Counter((int(train[i]["image_width"]), int(train[i]["image_height"]))
                              for i in plan["indices"][recovery.FIRST:recovery.LAST])
    assert shapes == {(720, 480): 498, (934, 696): 8, (992, 742): 6}
    with ZipFile(PACKAGE) as archive:
        archive.extract("irdst_e01_gpu_benchmark_samples_v1.csv", tmp_path)
    monkeypatch.setattr(recovery, "__file__", str(tmp_path / "worker.py"))
    panel = recovery.validation_panel(roles["full_epoch_selection"])
    assert set(panel) == recovery.SHAPES and sum(map(len, panel.values())) == 20


def test_python_313_ast_fingerprints_match_checkpoint_on_current_python():
    notebook = fixture.PROJECT / "notebooks/06_DNANet.ipynb"
    values = {path.name: recovery.protocol.fingerprint(recovery.checkpoint_ast(tree))
              for path, tree, _ in recovery.full.notebook_selection(notebook, "dnanet")}
    assert values == {
        "06_DNANet.ipynb": "191470840a35a6bc10a7335ba4b294347e75c15e9ea8ebaf7b3e730ed010d2b6",
        "02_Preprocessing.ipynb": "aa4a127ae6c44b6719ddb58667c58a5c7e533d862f66cd86301bf842a5715039",
    }


def test_direct_e12_binds_the_e3_review_and_keeps_scientific_terminal_gate(tmp_path):
    archive = tmp_path / "epoch_archive"
    archive.mkdir()
    identifier = "a" * 32
    payload = archive / f"{identifier}.pt"
    payload.write_bytes(b"immutable E3 archive fixture")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    ref = {"id": identifier, "sha256": digest, "sequence": 31}
    state = {"completed_epoch": 3, "history": [{"epoch": n} for n in range(1, 4)]}
    identity = {"config": {"initial_epochs": 3, "max_epochs": 12}}
    recovery.manual.publish_record(archive / f"{identifier}.json", {"epoch": 3, "checkpoint": ref,
                                                                   "identity_sha256": recovery.protocol.fingerprint(identity)})
    with pytest.raises(RuntimeError, match="completed E5"):
        recovery.authorize_intermediate_review(tmp_path, state, ref, identity, 12, {})
    review = {"mode": "log_and_continue", "reviewed_epoch": 3, "checkpoint_id": identifier,
              "checkpoint_sha256": digest, "evidence": "operator review E3; keep reporting E5 and E8"}
    request = {"intermediate_review": review}
    assert recovery.authorize_intermediate_review(tmp_path, state, ref, identity, 12, request) == review
    with pytest.raises(RuntimeError, match="explicit operator review"):
        recovery.authorize_intermediate_review(tmp_path, state, ref, identity, 8, request)
    payload.write_bytes(b"bad bytes")
    with pytest.raises(RuntimeError, match="verified archive"):
        recovery.authorize_intermediate_review(tmp_path, state, ref, identity, 12, request)
    config = identity["config"]
    execution = {"initial_reviewed": [3], "no_feasible_reviewed": [], "pause_after_epoch": 12}
    progress = {"first_feasible_epoch": 1, "best_point": {"epoch": 3}, "early_stopped": False}
    assert all(recovery.protocol.boundary_status(config, execution, epoch, progress) == ("Running", None)
               for epoch in (3, 5, 8, 11))
    assert recovery.protocol.boundary_status(config, execution, 12, progress) == ("Completed", "maximum_epochs")
    assert recovery.protocol.boundary_status(config, execution, 12, progress | {"first_feasible_epoch": None}) == (
        "Paused", "no_feasible_review")


def test_campaign_revision_includes_spent_cu_and_preserves_previous_authorization(tmp_path):
    identifier = "b" * 32
    old = {"approved_run_millicu": 110_000}
    budget = {"approved_run_millicu": 110_000, "campaign_limit_millicu": 80_000,
              "attempt_millicu": 9000, "cu_per_hour": 2.73}
    previous = {"attempt": identifier, "budget": budget}
    pointer = tmp_path / "last_attempt.json"
    recovery.manual.publish_record(pointer, previous)
    saved = pointer.read_bytes()
    ref = {"id": "a" * 32, "sha256": "e" * 64, "sequence": 31}
    events = tmp_path / "attempts" / identifier / "events.jsonl"
    events.parent.mkdir(parents=True)
    terminal = {"event": "mounted_status_verified", "sequence": 31, "estimated_cu": 7.286608506799592,
                "run_id": recovery.RUN, "attempt": identifier, "cu_rate": 2.73}
    events.write_text(json.dumps(terminal) + "\n", encoding="utf-8")
    revision = {"revision": "80cu-r1", "g18_sha256": recovery.G18_SHA, "limit_millicu": 80_000,
                "prior_attempt": identifier, "prior_attempt_sha256": hashlib.sha256(saved).hexdigest(),
                "checkpoint": ref, "spent_millicu": 7300, "observed_balance_millicu": 143_770,
                "reconciliation": "terminal metering and account balance"}
    plan = budget | {"remaining_run_millicu": 72_700, "campaign_revision": revision}
    check = recovery.authorize_campaign_budget
    check(tmp_path, plan, old, previous, pointer, ref, required=True)
    with pytest.raises(RuntimeError, match="historical ceiling"):
        check(tmp_path, plan | {"approved_run_millicu": 80_000}, old, previous, pointer, ref, required=True)
    with pytest.raises(RuntimeError, match="7287 mCU"):
        check(tmp_path, plan | {"campaign_revision": revision | {"spent_millicu": 7286}},
              old, previous, pointer, ref, required=True)
    with pytest.raises(RuntimeError, match="observed balance"):
        check(tmp_path, plan | {"remaining_run_millicu": 72_701}, old, previous, pointer, ref, required=True)
    with pytest.raises(RuntimeError, match="preceding signed attempt"):
        check(tmp_path, plan, old, None, pointer, ref, required=True)
    events.write_text("truncated\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="9000 mCU"):
        check(tmp_path, plan, old, previous, pointer, ref, required=True)
    with pytest.raises(RuntimeError, match="budget revision"):
        check(tmp_path, budget | {"remaining_run_millicu": 33_340}, old, previous, pointer, ref, required=True)
    assert pointer.read_bytes() == saved


def test_interrupted_budget_reconciliation_requires_persisted_meter_and_different_vm(tmp_path):
    attempt, evidence_id = "b" * 32, "c" * 32
    old_vm, new_vm = "old-vm", "new-vm"
    ref = {"id": "a" * 32, "sha256": "e" * 64, "sequence": 110}
    head = {"writer": f"{attempt}:held", "watermark": "head-110"}
    historical = {"approved_run_millicu": 110_000}
    old_revision = {"revision": "r3", "limit_millicu": 80_000, "spent_millicu": 22_785,
                    "observed_balance_millicu": 128_540}
    previous = {"attempt": attempt, "runtime": old_vm, "started_at": "2026-12-04T04:42:32+00:00",
                "budget": {"attempt_millicu": 57_215, "cu_per_hour": 2.73, "campaign_revision": old_revision}}
    pointer = tmp_path / "last_attempt.json"
    recovery.manual.publish_record(pointer, previous)
    prior_sha = recovery.training.manifest_digest(pointer)
    events = tmp_path / "attempts" / attempt / "events.jsonl"
    events.parent.mkdir(parents=True)
    base = {"run_id": recovery.RUN, "runtime": old_vm, "attempt": attempt}
    rows = [base | {"event": "e01_writer_claimed", "elapsed_s": 0,
                    "elapsed_runtime_s": 20, "cu_rate": 2.73},
            base | {"event": "checkpoint_verified", "elapsed_s": 50_093} | ref,
            base | {"event": "progress", "elapsed_s": 50_350.554}]
    events.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    evidence = tmp_path / "manual" / "budget_reconciliations" / f"{evidence_id}.json"
    evidence.parent.mkdir(parents=True)
    termination = "Colab showed only the current L4, a different boot ID and no previous worker."
    record = {"id": evidence_id, "run_id": recovery.RUN, "previous_attempt": attempt,
              "previous_attempt_sha256": prior_sha, "previous_runtime": old_vm, "current_runtime": new_vm,
              "checkpoint": ref, "events_sha256": recovery.training.manifest_digest(events), **head,
              "termination_evidence": termination, "baseline_balance_millicu": 128_540,
              "balance_millicu": 90_320, "observed_at": "2026-12-04T21:00:00+00:00",
              "balance_evidence": "Observed 90.32 CU in Colab Resources"}
    recovery.manual.publish_record(evidence, record)
    cell = PACKAGING / "v1.3.3-dnanet-g18/G110_Continuation_Cell.py"
    source = ast.parse(cell.read_text(encoding="utf-8"))
    revision_function = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                             and node.name == "campaign_revision")
    namespace = {"PRIOR": attempt, "G110": ref}
    exec(compile(ast.Module(body=[revision_function], type_ignores=[]), str(cell), "exec"), namespace)
    revision = namespace["campaign_revision"](prior_sha, old_revision | {"g18_sha256": recovery.G18_SHA},
                                               61_105, 90_220, evidence_id,
                                               recovery.training.manifest_digest(evidence))
    assert "previous_attempt" not in revision and "previous_attempt_sha256" not in revision
    plan = historical | {"remaining_run_millicu": 18_895, "attempt_millicu": 15_000, "campaign_revision": revision}
    handoff = {"run_id": recovery.RUN, "previous_attempt": attempt, "previous_runtime_stopped": True,
               "evidence": termination}

    def authorize(candidate, runtime=new_vm, fence=head):
        recovery.authorize_campaign_budget(tmp_path, candidate, historical, previous, pointer, ref,
                                           required=True, head=fence, runtime=runtime, handoff=handoff)

    authorize(plan)
    with pytest.raises(RuntimeError, match="80000 mCU"):
        authorize(plan | {"campaign_revision": {k: v for k, v in revision.items()
                                                  if k != "interrupted_attempt_evidence"}})
    with pytest.raises(RuntimeError, match="VM handoff"):
        authorize(plan, runtime=old_vm)
    with pytest.raises(RuntimeError, match="VM handoff"):
        authorize(plan, fence=head | {"writer": f"{'d' * 32}:held"})
    with pytest.raises(RuntimeError, match="61005|61105"):
        authorize(plan | {"campaign_revision": revision | {"spent_millicu": 61_004}})
    recovery.manual.publish_record(evidence, record | {"balance_millicu": 94_000})
    with pytest.raises(RuntimeError, match="metered lower bound"):
        authorize(plan | {"campaign_revision": revision | {"interrupted_attempt_evidence": {
            "id": evidence_id, "sha256": recovery.training.manifest_digest(evidence)}}})
    with pytest.raises(RuntimeError, match="VM handoff"):
        authorize(plan)
