"""Run the CPU-only E01 and historical regression suite and record its result."""

import argparse
import json
import os
import platform
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", IRSTD_SYNTHETIC_CUDA="0", IRSTD_DIAGNOSTIC_TEST_DEVICE="cpu",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import torch
    import test_e01_full_training as fixture

    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failed = len(result.errors) + len(result.failures) + len(result.unexpectedSuccesses)
    outcomes = {key: [{"test": test.id(), "detail": detail} for test, detail in getattr(result, key)]
                for key in ("errors", "failures", "skipped")}
    report = {"tests_run": result.testsRun, "passed": result.testsRun - failed - len(result.skipped),
              "failed": failed, "skipped": len(result.skipped), "outcomes": outcomes,
              "synthetic_successful_optimizer_updates": fixture.SYNTHETIC_UPDATES,
              "scientific_optimizer_updates": 0, "environment": {
                  "platform": platform.system(), "python": platform.python_version(),
                  "torch": str(torch.__version__), "device": "CPU", "cuda_visible_devices": "-1"},
              "local_concurrency": "three distinct run owners plus one duplicate contender using SQLite and spawn",
              "production_cloud_validation": False}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "outcomes"}, indent=2))
    raise SystemExit(not result.wasSuccessful())
