"""Durable E06 termination diagnostics and session cleanup."""

import hashlib
import json
import os
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class Session:
    def __init__(self, fallback, work, started, minutes, allowance, rate, prior_minutes, reserve,
                 *, drive_available=lambda: True, clock=time.monotonic, timer_factory=threading.Timer):
        self.clock, self.timer_factory = clock, timer_factory
        self.drive_available = drive_available
        self.started, self.rate = started - prior_minutes * 60, rate
        self.budget = {"session_minutes": minutes, "cu_allowance": allowance, "estimated_cu_per_hour": rate,
                       "minutes_before_first_cell": prior_minutes, "cleanup_reserve_seconds": reserve}
        self.hard_deadline = self.started + min(minutes * 60, allowance * 3600 / rate)
        self.deadline = self.hard_deadline - reserve
        self.session_id = uuid.uuid4().hex
        self.fallback = Path(fallback) / self.session_id
        self.work = Path(work) / self.session_id
        self.reports = None
        self.context = {"operation": "session_setup", "epoch": None, "phase": None,
                        "samples": None, "optimizer_step": None, "latest_verified_checkpoint": None}
        self.guard = threading.RLock()
        self.cleaned = False
        self.watchdog_fired = False
        self.failure = None
        self.timer = None

    def update(self, **fields):
        with self.guard:
            self.context.update(fields)

    def bind(self, reports, attempt):
        with self.guard:
            self.reports = Path(reports)
            self.context.update(attempt)

    def deadline_state(self):
        now = self.clock()
        return {**self.budget, "elapsed_seconds": now - self.started,
                "cooperative_remaining_seconds": self.deadline - now,
                "watchdog_remaining_seconds": self.hard_deadline - now,
                "watchdog_fired": self.watchdog_fired,
                "watchdog_armed": self.timer is not None and not self.cleaned}

    @staticmethod
    def write_verified(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if path.read_bytes() != payload:
            raise OSError(f"Termination diagnostic readback differs: {path}")

    def record(self, filename, reason, *, error=None, main_thread_stack=None):
        with self.guard:
            data = {"schema": "e06-termination-v1", "session_id": self.session_id,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(), "termination_reason": reason,
                    **self.context, "deadline": self.deadline_state()}
            if error is not None:
                data.update(exception_type=type(error).__name__, exception_message=str(error),
                            traceback="".join(traceback.format_exception(error)))
            if main_thread_stack:
                data["main_thread_stack"] = main_thread_stack
            payload = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            locations = [self.reports, self.fallback] if self.drive_available() else []
            for directory in dict.fromkeys(locations):
                if directory is None:
                    continue
                try:
                    path = directory / filename
                    self.write_verified(path, payload)
                except Exception as persistence_error:
                    print(f"E06 diagnostic write/readback failed: {persistence_error}", flush=True)
                else:
                    print(f"E06 diagnostic verified: {path} SHA-256 {hashlib.sha256(payload).hexdigest()}",
                          flush=True)
                    return path
            try:
                self.write_verified(self.work / filename, payload)
            except Exception as local_error:
                print(f"E06 local diagnostic write failed: {local_error}", flush=True)
            print(payload.decode("utf-8"), flush=True)
            return None

    def record_failure(self, error):
        with self.guard:
            if self.failure is error:
                return
            self.failure = error
            print("".join(traceback.format_exception(error)), flush=True)
            reason = "python_interrupt" if isinstance(error, KeyboardInterrupt) else "python_exception"
            self.record("termination.json", reason, error=error)

    @contextmanager
    def capture_failure(self):
        try:
            yield
        except BaseException as error:
            try:
                self.record_failure(error)
            except BaseException as diagnostic_error:
                print(f"E06 failure reporting failed: {diagnostic_error}", flush=True)
            raise

    def run(self, execute, flush_drive, unassign):
        def cleanup():
            with self.guard:
                if self.cleaned:
                    return
                self.cleaned = True
            try:
                print(f"Estimated session CU: {(self.clock() - self.started) * self.rate / 3600:.3f}. "
                      "Check the Colab balance for actual use.", flush=True)
                for name, action in (("drive_flush", flush_drive), ("runtime_unassign", unassign)):
                    try:
                        action()
                    except BaseException as error:
                        try:
                            self.record(f"cleanup-{name}.json", f"{name}_failed", error=error)
                        except BaseException as record_error:
                            print(f"E06 cleanup diagnostic failed: {record_error}", flush=True)
            finally:
                if self.timer is not None:
                    self.timer.cancel()

        def watchdog():
            with self.guard:
                if self.cleaned:
                    return
                self.watchdog_fired = True
                frame = sys._current_frames().get(threading.main_thread().ident)
                stack = "".join(traceback.format_stack(frame)) if frame is not None else None
                try:
                    self.record("watchdog.json", "watchdog_deadline", main_thread_stack=stack)
                except BaseException as error:
                    print(f"E06 watchdog reporting failed: {error}", flush=True)
            cleanup()

        try:
            with self.capture_failure():
                if self.clock() >= self.deadline:
                    raise TimeoutError("The session needs enough time for a checkpoint and cleanup.")
                self.timer = self.timer_factory(max(0, self.hard_deadline - self.clock()), watchdog)
                self.timer.daemon = True
                self.timer.start()
                result = execute(self.deadline)
                if isinstance(result, dict) and not self.watchdog_fired:
                    self.update(status=result.get("status"))
                    self.record("termination.json", result.get("reason") or "training_returned")
                return result
        finally:
            cleanup()
