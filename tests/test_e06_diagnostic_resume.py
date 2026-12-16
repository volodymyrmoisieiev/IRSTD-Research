"""Targeted CPU regression checks for E06 diagnostic resume."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_e01_full_training import SyntheticRun, assert_equal, execution, protocol, training
from e01_colab_manual import publish_record
from e06_continuation import DiagnosticGenerations, DiagnosticSegFormerRun, diagnostic_interval, diagnostic_journal_identity
from e06_session import Session


class Clock:
    now = 0

    def __call__(self):
        return self.now


class Timer:
    def __init__(self, seconds, callback):
        self.seconds, self.callback = seconds, callback
        self.started = self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True


def session_at(root, clock):
    return Session(root / "drive", root / "vm", 0, 440, 9.2, 1.24, 0, 180,
                   clock=clock, timer_factory=Timer)


class DiagnosticTests(unittest.TestCase):
    def test_exception_is_verified_before_cleanup_even_when_flush_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = session_at(root, Clock())
            reports = root / "attempt/reports"
            session.bind(reports, {"attempt": "fixture"})
            checkpoint = {"id": "fixture-generation", "sequence": 10}
            session.update(operation="load_train_sample", epoch=2, samples=1120, optimizer_step=7037,
                           latest_verified_checkpoint=checkpoint)
            calls = []

            def execute(deadline):
                self.assertEqual(deadline, 437 * 60)
                self.assertTrue(session.timer.started)
                raise ValueError("fixture data failure")

            def flush():
                evidence = json.loads((reports / "termination.json").read_text())
                self.assertEqual((evidence["exception_type"], evidence["termination_reason"]),
                                 ("ValueError", "python_exception"))
                self.assertIn("in execute", evidence["traceback"])
                self.assertEqual(evidence["exception_message"], "fixture data failure")
                self.assertEqual((evidence["epoch"], evidence["samples"], evidence["optimizer_step"]), (2, 1120, 7037))
                self.assertEqual(evidence["latest_verified_checkpoint"], checkpoint)
                self.assertEqual(evidence["deadline"]["watchdog_remaining_seconds"], 440 * 60)
                calls.append("flush")
                raise OSError("fixture flush failure")

            def unassign():
                evidence = json.loads((reports / "cleanup-drive_flush.json").read_text())
                self.assertEqual(evidence["termination_reason"], "drive_flush_failed")
                calls.append("unassign")

            with self.assertRaisesRegex(ValueError, "fixture data failure"):
                session.run(execute, flush, unassign)
            self.assertEqual(calls, ["flush", "unassign"])
            self.assertTrue(session.timer.cancelled)

    def test_watchdog_writes_reason_before_teardown_and_only_cleans_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            clock = Clock()
            session = session_at(root, clock)
            calls = []

            def execute(deadline):
                clock.now = 240
                self.assertLess(clock(), deadline)
                self.assertEqual(session.timer.seconds, 440 * 60)
                clock.now = 440 * 60
                session.timer.callback()
                return "fixture callback returned"

            def unassign():
                data = json.loads((session.fallback / "watchdog.json").read_text())
                self.assertEqual(data["termination_reason"], "watchdog_deadline")
                self.assertTrue(data["deadline"]["watchdog_fired"])
                self.assertEqual(data["deadline"]["cooperative_remaining_seconds"], -180)
                self.assertIn("execute", data["main_thread_stack"])
                calls.append("unassign")

            session.run(execute, lambda: calls.append("flush"), unassign)
            self.assertEqual(calls, ["flush", "unassign"])

    def test_allowance_and_prior_minutes_are_in_accounted_seconds(self):
        clock = Clock()
        clock.now = 100
        session = Session("drive", "vm", clock(), 440, 1.0, 2.0, 5, 180, clock=clock)
        self.assertEqual(session.hard_deadline - clock(), 1500)
        self.assertEqual(session.deadline - clock(), 1320)

    def test_short_interval_restores_exact_last_completed_window_after_exception(self):
        release = {"diagnostic_checkpoint_interval_seconds": 120, "checkpoint_interval_approval": "approved"}
        with self.assertRaises(PermissionError):
            diagnostic_interval({"checkpoint_interval_seconds": 120}, release)
        self.assertEqual(diagnostic_interval({}, release), 900)
        interval = diagnostic_interval({"checkpoint_interval_seconds": 120, "checkpoint_interval_approval": "approved"},
                                       release)
        clock = Clock()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = SyntheticRun(root, initial=1, size=20, batch=1, accumulation=4)
            legacy = fixture.run
            session = session_at(root, clock)
            reported = []

            def completed_window(window, updated):
                clock.now += 60
                reported.append(updated)
                if len(reported) == 3:
                    raise ValueError("after third window")

            def diagnostic(stack):
                return DiagnosticSegFormerRun(stack.model, stack.optimizer, stack.scheduler, stack.scaler, stack.device,
                                              stack.config, stack.kernels, stack.data, fixture.store, fixture.output,
                                              fixture.emit, interval=interval, clock=clock, diagnostics=session,
                                              window_observer=completed_window)

            runner = diagnostic(legacy)
            with self.assertRaisesRegex(ValueError, "third window"):
                with session.capture_failure():
                    runner.fit(execution(initial=1), new=True)
            checkpoint = fixture.store.load(fixture.store.source)
            self.assertEqual((checkpoint["cursor"]["samples"], checkpoint["global_optimizer_step"]), (8, 2))
            self.assertEqual(fixture.store.source["sequence"], 2)
            failure = json.loads((session.fallback / "termination.json").read_text())
            self.assertEqual((failure["epoch"], failure["samples"], failure["optimizer_step"]), (1, 12, 3))
            second = diagnostic(legacy)

            def before_replay(*args, **kwargs):
                self.assertEqual(second.cursor["samples"], 8)
                assert_equal(second.model.state_dict(), checkpoint["model"])
                assert_equal(second.optimizer.state_dict(), checkpoint["optimizer"])
                assert_equal(second.scheduler.state_dict(), checkpoint["scheduler"])
                assert_equal(second.scaler.state_dict(), checkpoint["scaler"])
                assert_equal(training.rng_state(cuda=False), checkpoint["rng"])
                raise RuntimeError("verified replay before update")

            second.kernels["train_epoch"] = before_replay
            with self.assertRaisesRegex(RuntimeError, "before update"):
                second.fit(execution(initial=1, mode="continue"), new=False)
            self.assertEqual(fixture.store.source["sequence"], 2)

    def test_release_keeps_original_identity_and_generation_nine(self):
        with TemporaryDirectory() as directory:
            journal = Path(directory)
            backend = DiagnosticGenerations(journal, "a" * 32)
            backend.objects.mkdir()
            payload = backend.objects / f"{backend.baseline}.pt"
            payload.write_bytes(b"verified baseline")
            garbage = backend.objects / f"{'b' * 32}.pt"
            garbage.touch()
            identity = {"package_sha256": "old-package",
                        "code": {"e06_continuation.py": "old-runner", "training": "unchanged"},
                        "config": {"seed": 2026}}
            digest = protocol.fingerprint(identity)
            path = journal / "full_run.json"
            publish_record(path, {"identity": identity, "identity_sha256": digest})
            release = {"journal_owner_file_sha256": training.manifest_digest(path), "journal_identity_sha256": digest,
                       "legacy_package_sha256": "old-package", "legacy_runner_sha256": "old-runner",
                       "retained_baseline": {"id": backend.baseline, "sha256": training.manifest_digest(payload),
                                             "bytes": payload.stat().st_size}}
            candidate = identity | {"package_sha256": "new-package",
                                    "code": identity["code"] | {"e06_continuation.py": "new-runner"}}
            self.assertEqual(diagnostic_journal_identity(journal, candidate, release), identity)
            with self.assertRaises(ValueError):
                diagnostic_journal_identity(journal, candidate | {"config": {"seed": 1}}, release)
            backend.rotate(set())
            self.assertTrue(payload.is_file())
            self.assertFalse(garbage.exists())


if __name__ == "__main__":
    unittest.main()
