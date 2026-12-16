"""CPU checks of the E01 production overlay using disposable local journals."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

import test_e01_full_training as fixture

import e01_colab_manual as manual
import e01_colab_production as production
import training_state as training
from test_drive_conditional import FakeDrive


T4 = {"cuda_devices": [["Tesla T4", [7, 5]]], "driver": "fixture-t4", "torch_version": "fixture"}
L4 = {"cuda_devices": [["NVIDIA L4", [8, 9]]], "driver": "fixture-l4", "torch_version": "fixture"}
RUN = production.launch.RUN_IDS["unet"]


def test_gpu_and_migration_authorization():
    for name, capability, gib, expected in (
        ("Tesla T4", (7, 5), 15, "t4"), ("NVIDIA L4", (8, 9), 22, "l4"),
        ("NVIDIA A100-SXM4-40GB", (8, 0), 39.5, "a100-40gb"),
        ("NVIDIA A100 80GB PCIe", (8, 0), 79, "a100-80gb"),
    ):
        info = {"gpu": name, "capability": capability, "total_vram_bytes": gib * 1024**3}
        assert production.runtime_gpu(info) == production.runtime_gpu(info, expected) == expected
        with pytest.raises(PermissionError):
            production.runtime_gpu(info, "other")
    with pytest.raises(ValueError):
        production.gpu_type("NVIDIA A100-SXM4-40GB", (8, 0), 80 * 1024**3)
    with pytest.raises(ValueError):
        production.gpu_type("NVIDIA H100", (9, 0), 80 * 1024**3)
    ref = {"id": "a" * 32, "sha256": "b" * 64}
    assert production.verify_transition(RUN, T4, T4, "t4", "t4", ref, None) is None
    with pytest.raises(PermissionError):
        production.verify_transition(RUN, T4, L4, "t4", "l4", ref, None)
    token = production.migration_token(RUN, "t4", "l4", ref)
    approval = {"token": token, "evidence": "fixture"}
    assert production.verify_transition(RUN, T4, L4, "t4", "l4", ref, approval)["source"] == ref
    with pytest.raises(ValueError, match="frozen numerical"):
        production.verify_transition(RUN, T4, L4 | {"torch_version": "changed"}, "t4", "l4", ref, approval)


def test_writer_conflict_same_vm_release_and_replacement():
    drive_id = production.NOTEBOOK_IDS["unet"]
    drive = FakeDrive(drive_id)
    first, second = (production.DriveWriter(drive, drive_id) for _ in range(2))
    original = {"attempt": "a" * 32, "runtime": "vm-1", "run_id": RUN}
    newer = original | {"attempt": "b" * 32}
    first.probe()
    second.probe()
    drive.patch_faults.append(lambda apply: drive.Response(412))
    with pytest.raises(PermissionError, match="stale_precondition"):
        first.claim(original, None, None, new=True)
    first.claim(original, None, None, new=True)
    evidence = {"run_id": RUN, "previous_attempt": original["attempt"],
                "previous_runtime_stopped": True, "evidence": "fixture"}
    with pytest.raises(PermissionError, match="Writer .* held"):
        second.claim(newer, evidence, original, new=False)
    second.claim(newer | {"runtime": "vm-2"}, evidence, original, new=False)
    with pytest.raises(PermissionError, match="no longer holds"):
        first.check(force=True)
    second.release()
    first.claim(newer | {"attempt": "c" * 32, "runtime": "vm-2"}, None, newer, new=False)
    first.release()
    drive.enforce_if_match = False
    with pytest.raises(PermissionError, match="unsupported_conditional_writes"):
        second.probe()


def run_for(root, writer, execution, *, runtime=T4, migration=None, on_event=None, legacy=False):
    mounted, archive = root / "mounted", root / "epoch_archive"
    root.mkdir(exist_ok=True)
    instance = fixture.SyntheticRun(root / f"vm-{len(list(root.glob('vm-*')))}", initial=1, batch=1,
                                    accumulation=4, on_event=on_event)
    instance.identity["runtime"] = runtime
    if legacy:
        store = manual.MountedCheckpoints(instance.directory, mounted, instance.identity, instance.emit)
    else:
        kind = production.gpu_from_fingerprint(runtime)
        store = production.ProductionCheckpoints(instance.directory, mounted, archive, instance.identity,
                                                instance.emit, writer, {"run_id": RUN, "migration": migration},
                                                kind, execution)
    instance.store = instance.run.store = store
    return instance


def writer_fixture():
    drive_id = production.NOTEBOOK_IDS["unet"]
    writer = production.DriveWriter(FakeDrive(drive_id), drive_id)
    writer.probe()
    writer.claim({"run_id": RUN, "runtime": "fixture", "attempt": "a" * 32}, None, None, new=True)
    return writer


def test_mid_epoch_migration_failure_and_success(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    torch.set_num_threads(1)
    initial = fixture.execution(1, cap=1)
    reference = fixture.SyntheticRun(tmp_path / "reference", initial=1, batch=1, accumulation=4)
    reference.fit(initial)
    writer = writer_fixture()

    def cut_after_window(run, event, _):
        if event == "checkpoint_verified" and run.run.cursor["samples"] == 4:
            raise fixture.CutPower("source stopped")

    attempt = run_for(tmp_path / "run", writer, initial, on_event=cut_after_window)
    with pytest.raises(fixture.CutPower, match="source stopped"):
        attempt.fit(initial)
    committed = attempt.store.source
    history = writer.head
    continuation = fixture.execution(1, mode="continue", cap=1)
    rejected = run_for(tmp_path / "run", writer, continuation, runtime=L4)
    with pytest.raises(PermissionError, match="Cross-GPU migration requires token"):
        rejected.fit(continuation, new=False)
    assert writer.head == history
    token = production.migration_token(RUN, "t4", "l4", committed)
    approval = {"token": token, "evidence": "synthetic"}

    def cut_before_target_commit(_run, event, _):
        if event == "checkpoint_start":
            raise fixture.CutPower("target stopped before commit")

    failed = run_for(tmp_path / "run", writer, continuation, runtime=L4, migration=approval,
                     on_event=cut_before_target_commit)
    with pytest.raises(fixture.CutPower, match="before commit"):
        failed.fit(continuation, new=False)
    assert writer.head == history
    recovered = run_for(tmp_path / "run", writer, continuation, runtime=L4, migration=approval)
    recovered.fit(continuation, new=False)
    actual, expected = recovered.snapshot(), reference.snapshot()
    for key in ("model", "optimizer", "scheduler", "scaler", "rng", "plan", "progress", "optimizer_attempts", "overflow_total"):
        fixture.assert_equal(actual[key], expected[key])
    assert actual["e01_operational_gpu"] == "l4"
    assert attempt.consumed + recovered.consumed == reference.consumed


def test_legacy_archive_rotation_and_corrupted_latest(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    torch.set_num_threads(1)
    initial = fixture.execution(1, cap=1)
    writer = writer_fixture()
    legacy = run_for(tmp_path, writer, initial, legacy=True)
    legacy.fit(initial)
    protected = {path.name: training.manifest_digest(path) for path in legacy.store.backend.objects.glob("*.pt")}
    cap3 = fixture.execution(1, mode="continue", reviewed=(1,), cap=3)
    active = run_for(tmp_path, writer, cap3)
    active.fit(cap3, new=False)
    receipts = sorted((manual.read_record(path) for path in (tmp_path / "epoch_archive").glob("*.json")
                       if path.name != "legacy-generations.json"), key=lambda row: row["epoch"])
    assert [item["epoch"] for item in receipts] == [1, 2, 3]
    for item in receipts:
        ref = item["checkpoint"]
        payload = tmp_path / "epoch_archive" / f"{ref['id']}.pt"
        assert training.manifest_digest(payload) == ref["sha256"]
    for name, digest in protected.items():
        assert training.manifest_digest(legacy.store.backend.objects / name) == digest
    latest = active.store.source
    active.store.backend.payload(latest).write_bytes(b"bad hash")
    recovered = run_for(tmp_path, writer, cap3)
    recovered.fit(cap3, new=False)
    assert recovered.snapshot()["completed_epoch"] == 3
    assert any(event["event"] == "checkpoint_rejected" and event["generation"] == latest["id"]
               for event in recovered.events)
    assert (tmp_path / "epoch_archive" / f"{latest['id']}.json").is_file()


@pytest.mark.parametrize("prefix", ["25_UNet", "26_DNANet"])
def test_notebook_configuration_requires_explicit_caps(prefix):
    candidate = fixture.PROJECT / "outputs/full_training_preparation/colab_packaging/v1.2.1-candidate"
    if not candidate.is_dir():
        pytest.skip("Authorized v1.2.1 integration package required")
    notebook = next(candidate.glob(f"{prefix}*v1.2.1.ipynb"))
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    scope = {"Path": Path, "time": production.time}
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{prefix}:cell {index}", "exec")
    exec("".join(cells[3]["source"]), scope)
    settings = scope["SETTINGS"]
    companion = candidate / scope["COMPANION_PATH"].name
    assert settings["companion_sha256"] == training.manifest_digest(companion)
    with ZipFile(companion) as bundle:
        for name in ("e01_colab_production.py", "drive_conditional.py"):
            assert bundle.read(name) == (fixture.PROJECT / "notebooks" / name).read_bytes()
    assert settings["mode"] == "inspect_environment" and settings["authorize_training"] is False
    settings.update(mode="launch_initial", approved_gpu="t4")
    with pytest.raises(PermissionError, match="explicit run-bound"):
        production.approved_row(settings)
    settings.update(authorize_training=True, full_authorization=scope["RUN_ID"], resume_policy="new",
                    approved_validation_precision="fp32", max_epochs=50)
    execution = settings["execution"]
    execution.update(approval="test", benchmark_review="test", precision_review="test",
                     readiness=dict.fromkeys(production.launch.MANUAL_EVIDENCE, "test"))
    with pytest.raises(PermissionError, match="through:3"):
        production.approved_row(settings)
    execution["epoch_authorization"] = f"{scope['RUN_ID']}:through:3"
    assert production.approved_row(settings)["physical_batch_size"] == 1
    settings.update(mode="continue_authorized", resume_policy="required", pause_after_epoch=12)
    execution["epoch_authorization"] = f"{scope['RUN_ID']}:through:12"
    with pytest.raises(PermissionError, match="completed epoch 5"):
        production.approved_row(settings)
    execution["epoch5_review"] = "fixture approved completed epoch 5"
    assert production.approved_row(settings)["max_epochs"] == 50
