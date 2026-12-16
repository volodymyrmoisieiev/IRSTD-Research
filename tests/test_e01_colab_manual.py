"""Mounted-store regression on disposable local directories, with no external services."""

import json
import time
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_e01_full_training as fixture

import e01_colab_launch as launch
import e01_colab_manual as manual


class ManualColabTests(unittest.TestCase):
    def test_launcher_defaults_to_manual_without_credentials_and_isolates_runs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "runs").mkdir()
            work = root / "vm"
            observed = []

            def worker(row, paths, runtime, notebook, architecture, attempt, *, managed):
                self.assertIsInstance(managed, launch.ManualAttempt)
                run_id = row["run_id"]
                self.assertEqual(managed.run, root / "runs" / run_id)
                self.assertEqual(managed.remote.parent, managed.run / "attempts")
                self.assertEqual(paths["full_dataset_root"], work / "cache" / run_id)
                with managed.checkpoints(paths["checkpoint_root"], {}, row["full_execution"]) as store:
                    self.assertEqual(store.backend.directory, managed.run / "manual/checkpoints")
                observed.append(run_id)
                return {"run_id": run_id}

            with patch.object(launch, "credentials", side_effect=AssertionError("Credentials accessed")), \
                 patch.object(launch, "runtime_id", return_value="test-vm"), \
                 patch.object(launch, "environment", return_value={"gpu": "test", "free_vram_bytes": 10,
                                                                  "capability": (7, 5)}), \
                 patch.object(launch.cache, "frozen_roles", return_value=({}, {})), \
                 patch.object(launch.cache, "mask_hashes", return_value={}), \
                 patch.object(launch.cache, "verify_prepared_cache"), \
                 patch.object(fixture.full, "run_worker", side_effect=worker):
                for architecture, run_id in launch.RUN_IDS.items():
                    settings = {"mode": "launch_initial", "architecture": architecture, "run_id": run_id,
                                "environment": "Local", "persistent_output_root": root, "local_work_root": work,
                                "local_cache_root": work / "cache" / run_id, "authorize_training": True,
                                "full_authorization": run_id, "resume_policy": "new", "package_sha256": "fixture",
                                "approved_gpu": "test", "approved_validation_precision": "fp16",
                                "checkpoint_interval_seconds": 900, "pause_after_epoch": None,
                                "physical_batch_size": 1, "accumulation_steps": 4, "max_epochs": 12,
                                "budget": self.plan(run_id), "execution": {
                                    "run_id": run_id, "package_sha256": "fixture", "approval": "test only",
                                    "readiness": dict.fromkeys(launch.MANUAL_EVIDENCE, "test only"),
                                    "benchmark_review": "fixture", "precision_review": "fixture", "initial_epochs": 1,
                                    "initial_reviewed": [], "no_feasible_reviewed": []}}
                    self.assertEqual(launch.dispatch(root, {"files": {}}, settings)["run_id"], run_id)
                    with self.assertRaises(FileExistsError):
                        launch.dispatch(root, {"files": {}}, settings)
                    marker = manual.read_record(root / "runs" / run_id / "manual/last_attempt.json")
                    self.assertEqual(marker["budget"]["run_id"], run_id)
                    self.assertTrue((root / "runs" / run_id / "attempts" / marker["attempt"] / "events.jsonl").is_file())
            self.assertEqual(set(observed), set(launch.RUN_IDS.values()))
            self.assertEqual(len(observed), 3)

    def test_synthetic_budget_pause_hash_rollback_and_new_vm_without_local_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_id = "synthetic-manual-test"
            settings = {"mode": "manual_integration", "integration_action": "seed", "integration_run_id": run_id,
                        "environment": "Local", "persistent_output_root": root, "authorize_training": False}

            def dispatch(work, runtime, **changes):
                with patch("e01_colab_preflight.runtime_id", return_value=runtime), \
                     patch.object(launch, "credentials", side_effect=AssertionError("Credentials accessed")):
                    return launch.dispatch(fixture.PROJECT, {"files": {}}, settings | changes | {"local_work_root": work})

            with TemporaryDirectory() as first:
                seed = dispatch(first, "first-vm")
            self.assertFalse(Path(first).exists())
            self.assertEqual(seed["marker"], "MANUAL CPU SEED PAUSED")
            confirmation = {"run_id": run_id, "previous_attempt": seed["attempt"],
                            "previous_runtime_stopped": True, "evidence": "disposable first VM stopped"}
            with TemporaryDirectory() as second:
                for runtime, authorization in (("second-vm", None), ("first-vm", confirmation),
                                                ("second-vm", confirmation | {"previous_attempt": "0" * 32})):
                    with self.assertRaises(PermissionError):
                        dispatch(second, runtime, integration_action="recover", manual_resume=authorization)
                self.assertEqual(list(Path(second).glob("attempts/*/*")), [])
                recovered = dispatch(second, "second-vm", integration_action="recover", manual_resume=confirmation)
            self.assertEqual(recovered["marker"], "MANUAL CPU REPLACEMENT PASS")
            self.assertEqual(recovered["scientific_optimizer_updates"], 0)
            run = root / "integration" / run_id
            self.assertEqual(len(list((run / "attempts").iterdir())), 2)
            log = run / "attempts" / recovered["attempt"] / "events.jsonl"
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(event.get("rollback") is True and event.get("samples") == 4 for event in events))
            checkpoints = run / "manual/checkpoints"
            self.assertEqual(len(list(checkpoints.glob("commit-*.json"))), 2)
            self.assertLessEqual(len(list((checkpoints / "generations").glob("*.pt"))), 5)

    def test_post_train_survives_interrupted_validation_and_torn_newer_journal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            mounted = root / "mounted"

            def attach(candidate):
                candidate.store = candidate.run.store = manual.MountedCheckpoints(
                    candidate.directory, mounted, candidate.identity, candidate.emit)
                return candidate

            with TemporaryDirectory(dir=root) as first:
                def cut_validation(candidate, event, fields):
                    if event == "progress" and fields["phase"] == "validation":
                        raise fixture.CutPower()

                seed = attach(fixture.SyntheticRun(first, initial=1, on_event=cut_validation))
                with self.assertRaises(fixture.CutPower):
                    seed.fit()
                self.assertEqual(seed.store.source["phase"], "post_train")
                sequence = seed.store.source["sequence"]
            # Simulate the next slot being truncated before a new epoch-complete record could commit.
            (mounted / f"commit-{(sequence + 1) % 2}.json").write_text("{", encoding="utf-8")
            recovered = attach(fixture.SyntheticRun(root / "new-vm", initial=1))
            result = recovered.fit(fixture.execution(1, mode="continue"), new=False)
            self.assertEqual((result["completed_epoch"], result["global_optimizer_step"]), (1, 3))
            self.assertEqual(recovered.consumed, [])
            self.assertTrue(any(event["event"] == "commit_rejected" for event in recovered.events))

    def test_corrupt_attempt_blocks_resume_and_terminal_blocks_training(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_id = "synthetic-manual-test"
            old = {"run_id": run_id, "attempt": uuid.uuid4().hex, "runtime": "first-vm"}
            new = old | {"attempt": uuid.uuid4().hex, "runtime": "second-vm"}
            run = root / run_id
            with manual.attempt_paths(root / "vm1", run, old, new=True, confirmation=None,
                                      approval="fixture", budget={}):
                pass
            confirm = {"run_id": run_id, "previous_attempt": old["attempt"], "previous_runtime_stopped": True,
                       "evidence": "fixture teardown"}
            control = run / "manual"
            manual.publish_record(control / "terminal.json", {"status": "Completed"})
            with self.assertRaisesRegex(PermissionError, "terminal"):
                with manual.attempt_paths(root / "vm2", run, new, new=False, confirmation=confirm,
                                          approval="fixture", budget={}):
                    self.fail("terminal run reopened")
            (control / "last_attempt.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                with manual.attempt_paths(root / "vm2", run, new, new=False, confirmation=confirm,
                                          approval="fixture", budget={}, finalize_only=True):
                    self.fail("invalid handoff accepted")

    def test_manual_budget_must_fit_reconciled_remaining_cu(self):
        run_id = "synthetic-manual-test"
        plan = self.plan(run_id)
        with self.assertRaises(PermissionError):
            launch.ManualBudget(plan, "another-run", time.monotonic())
        with self.assertRaises(ValueError):
            launch.ManualBudget(plan | {"remaining_run_millicu": 1}, run_id, time.monotonic())

    @staticmethod
    def plan(run_id):
        return {"run_id": run_id, "approval": "fixture", "balance_evidence": "fixture", "approved_run_millicu": 5000,
                "remaining_run_millicu": 4000, "attempt_millicu": 2000, "cu_per_hour": 2,
                "rate_source": "user_entered", "rate_evidence": "fixture", "pause_reserve_seconds": 30}
