import json
import math
import os
import sys
import unittest
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(NOTEBOOKS))
import run_experiments as runner
import training_state as training


CONFIG = """
SEED = 2026
OUT = Path(os.environ["IRSTD_OUTPUT_ROOT"]) / "unet/implementation"
TRAINING = {
    "model": "unet", "model_variant": "fixture", "runtime": os.getenv("IRSTD_ENVIRONMENT", "local"),
    "seed": SEED, "preprocessing": {"input": "IR"}, "amp": True, "pin_memory": True,
    "largest_frames": False, "amp_initial_scale": 128, "workers": 0,
    "scheduler": {"factor": 0.5, "patience": 3, "min_lr": 1e-6},
    "learning_rate": 0.001, "weight_decay": 0.0001, "colab_cu_per_hour": None,
}
TRAINING, TRAIN_OUTPUT, CHECKPOINT_DIR = training.resolve_config(
    TRAINING, output_root=Path(os.environ["IRSTD_OUTPUT_ROOT"]),
    checkpoint_root=Path(os.environ["IRSTD_CHECKPOINT_ROOT"]), drive_mount="/content/drive",
)
"""

TRAIN = """
def run_fixture():
    checkpoint_dir, output = CHECKPOINT_DIR, TRAIN_OUTPUT
    config = {**TRAINING, "architecture": {}, "initialization": "from_scratch"}
    checksum = training.manifest_digest(os.environ["IRSTD_MANIFEST"])
    with training.run_lock(checkpoint_dir), training.run_lock(output):
        last = training.open_run(output, checkpoint_dir, config, checksum)
        if last is None:
            state = {"config": config, "manifest_sha256": checksum, "completed_epoch": 1,
                     "progress": {"best_metric": 0.25}}
            for name in ("best.pt", "last.pt"):
                training.write_json(checkpoint_dir / name, state)
            (output / "synthetic_epochs.txt").write_text("1", encoding="utf-8")
        (output / "history.csv").write_text("epoch,val_object_f1,evaluation_label\\n1,0.25,Validation\\n",
                                            encoding="utf-8")
        for name in ("run_metadata.json", "training_profile.json", "efficiency_measurements.json"):
            training.write_json(output / name, {})
        training.write_json(output / "history_metadata.json", {"best_checkpoint_epoch": 1})
        identifier = f"unet/Smoke/{config['experiment']}/{config['run_id']}/best-epoch-1"
        point = {"checkpoint_id": identifier, "threshold": 0.5}
        validation = output / "validation"
        validation.mkdir(exist_ok=True)
        training.write_json(validation / "operating_point.json", point)
        training.write_json(validation / "evaluation_metadata.json",
                            {"split": "Validation", "checkpoint_id": identifier, "operating_point": point})
        (validation / "object_detection.csv").write_text("synthetic\\n", encoding="utf-8")
        training.write_json(checkpoint_dir / "complete.json",
                            {"checkpoint_id": identifier, "best_epoch": 1,
                             "best_metric": 0.25, "early_stopped": False})

if TRAIN_OUTPUT is not None:
    run_fixture()
"""

REPORT = """
evaluation_inputs = {"Validation": None, "Official Test": None, "Clean Test": None}
def report():
    assert set(evaluation_inputs) == {"Validation"}
evaluation_reports = {}
report()
if CHECKPOINT_DIR is not None:
    assert (CHECKPOINT_DIR / "complete.json").is_file()
"""


def row(run_id="fixture", **changes):
    return dict(order=1, enabled=True, model="U-Net", experiment="E01", run_id=run_id, environment="Local",
                stage="Implementation", preprocessing="IR", physical_batch_size=1, accumulation_steps=4,
                max_epochs=0, resume="auto", seed=123, authorize_training=False,
                full_authorization=None, retry_failed=False) | changes


class ExperimentRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        project = self.root / "project"
        self.paths = runner.project_paths(project, "Local")
        self.paths.update(asset_root=str(project), output_root=str(project / "outputs"),
                          checkpoint_root=str(project / "checkpoints"),
                          manifest=str(project / "manifest.csv"), dataset_root=str(project / "dataset"))
        Path(self.paths["dataset_root"]).mkdir(parents=True)
        self.source = project / "notebooks/05_UNet.ipynb"
        self.source.parent.mkdir()
        for path in (project / "EXPERIMENT_PROTOCOL.md", Path(self.paths["manifest"]),
                     self.source.parent / "02_Preprocessing.ipynb",
                     self.source.parent / "training_state.py", self.source.parent / "model_reporting.py"):
            path.write_text("fixture", encoding="utf-8")
        self.runtime = {"environment": "Local", "host": "fixture"}

    def fixture(self, behavior=""):
        sources = ["import os\nfrom pathlib import Path\nimport training_state as training", CONFIG,
                   """print(f"seed={SEED}, batch={TRAINING['physical_batch_size']}, owner={os.getpid()}")
validation = {"fixture": {"status": "passed"}}
OUT.mkdir(parents=True, exist_ok=True)
training.write_json(OUT / "validation_summary.json", {"checks": validation})
""", TRAIN, REPORT, behavior]
        self.source.write_text(json.dumps({"cells": [
            {"cell_type": "code", "source": code, "metadata": {}} for code in sources
        ]}), encoding="utf-8")

    def execute(self, rows, **kwargs):
        return runner.execute_queue(rows, self.paths, self.runtime, None, dry_run=False, **kwargs)

    def test_order_filter_and_unique_ids(self):
        rows = [row("last", order=5), row("remote", environment="Colab"), row("off", enabled=False),
                row("first"), row("tie")]
        self.assertEqual([r["run_id"] for r in runner.ordered_queue(rows, "Hybrid", "Local")],
                         ["first", "tie", "last"])
        self.assertEqual([r["run_id"] for r in runner.ordered_queue(rows, "Colab", "Colab")], ["remote"])
        with self.assertRaises(ValueError):
            runner.ordered_queue(rows, "Local", "Colab")
        with self.assertRaisesRegex(ValueError, "unique"):
            runner.ordered_queue(rows + [row("FIRST", environment="Colab")], "Hybrid", "Local")

    def test_authorizations_and_dry_run(self):
        planned = row(stage="Smoke", max_epochs=1)
        with patch.object(runner, "launch", side_effect=AssertionError("dry-run launched")):
            result = runner.execute_queue([planned], self.paths, self.runtime, None)
        self.assertEqual(result[0]["status"], "Pending")
        self.assertFalse(Path(self.paths["output_root"]).exists())
        self.assertIn("authorize_training", self.execute([planned])[0]["error"])
        full = row(stage="Full", max_epochs=50, authorize_training=True)
        self.assertIn("full_execution", self.execute([full])[0]["error"])
        with self.assertRaises(PermissionError):
            runner.check_authorization({**full, "full_authorization": full["run_id"]})
        with self.assertRaises(ValueError):
            runner.ordered_queue([row(stage="Official Test")], "Local", "Local")

    def test_pilot_matrix_and_gpu_guard(self):
        matrix = runner.pilot_rows()
        local = runner.ordered_queue(matrix, "Hybrid", "Local")
        colab = runner.ordered_queue(matrix, "Hybrid", "Colab")
        self.assertEqual((len(local), len(colab), len({row["run_id"] for row in matrix})), (4, 2, 6))
        self.assertEqual([row["pos_weight"] for row in colab], [1, 1000])
        for row in matrix:
            with self.assertRaises(PermissionError):
                runner.check_authorization(row)
            runner.check_authorization({**row, "authorize_training": True})
        with self.assertRaises(ValueError):
            runner.check_authorization({**local[0], "authorize_training": True, "pos_weight": 1000})
        with self.assertRaises(ValueError):
            runner.check_authorization({**local[0], "authorize_training": True, "environment": "Colab"})

        gpu = {"uuid": "GPU-fixture"}
        config = {"stage": "Pilot", "model": "dnanet"}
        for response, expected in ((OSError("unavailable"), "Cannot verify"),
                                   ([["invalid"]], "Cannot verify"),
                                   ([[gpu["uuid"], str(os.getpid() + 1)]], "already has compute")):
            with self.subTest(response=response), patch.object(runner, "nvidia_query", side_effect=[response]):
                with self.assertRaisesRegex(RuntimeError, expected):
                    runner.verify_gpu_idle(gpu, config)
        with patch.object(runner, "nvidia_query", side_effect=[[], [[gpu["uuid"], "5999"]]]):
            with self.assertRaisesRegex(RuntimeError, "6000 MiB"):
                runner.verify_gpu_idle(gpu, config)
        with patch.object(runner, "nvidia_query", side_effect=[[], [[gpu["uuid"], "6000"]]]):
            runner.verify_gpu_idle(gpu, config)

    def test_subprocesses_parameters_and_completed_skip(self):
        self.fixture()
        original = self.source.read_bytes()
        rows = [row("a", physical_batch_size=2), row("b", seed=456)]
        first, second = self.execute(rows)
        self.assertEqual([first["status"], second["status"]], ["Completed", "Completed"])
        self.assertEqual(len({os.getpid(), first["pid"], second["pid"]}), 3)
        self.assertIn("seed=123, batch=2", Path(first["log"]).read_text(encoding="utf-8"))
        self.assertIn("seed=456, batch=1", Path(second["log"]).read_text(encoding="utf-8"))
        self.assertEqual(self.execute(rows)[0]["status"], "Skipped")
        self.assertEqual(runner.status_view(self.paths, rows[0]), first)
        for planned in rows:
            self.assertTrue((Path(self.paths["output_root"]) / "unet/implementation" / planned["run_id"] /
                             "validation_summary.json").is_file())
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(self.execute([row("a", physical_batch_size=3)])[0]["status"], "Failed")
        self.assertEqual(runner.status_view(self.paths, rows[0]), first)

    def test_error_policy_and_failed_retry(self):
        self.fixture("if TRAINING['run_id'] == 'bad': raise ValueError('synthetic failure')")
        rows = [row("bad"), row("next")]
        self.assertEqual([r["status"] for r in self.execute(rows)], ["Failed"])
        self.assertEqual(runner.status_view(self.paths, rows[1])["status"], "Pending")
        self.assertEqual([r["status"] for r in self.execute(rows, stop_on_error=False)], ["Skipped", "Completed"])
        self.fixture()
        self.assertEqual(self.execute([row("bad", retry_failed=True)])[0]["status"], "Completed")
        self.fixture("if TRAINING['run_id'] == 'fail': raise ValueError('failure')")
        self.assertEqual([r["status"] for r in self.execute([row("fail"), row("another")], stop_on_error=False)],
                         ["Failed", "Completed"])

    def test_interrupted_process_and_restart(self):
        self.fixture("os._exit(14)")
        planned = row()
        result = self.execute([planned, row("next")])
        self.assertEqual([r["status"] for r in result], ["Interrupted"])
        self.assertEqual(runner.status_view(self.paths, planned)["status"], "Interrupted")
        self.fixture()
        self.assertEqual(self.execute([planned])[0]["status"], "Completed")

    def test_duplicate_writer(self):
        self.fixture()
        planned = row()
        lock = Path(self.paths["checkpoint_root"]) / ".experiment_runner" / planned["run_id"]
        with training.run_lock(lock):
            result = self.execute([planned])[0]
        self.assertEqual(result["status"], "Failed")
        self.assertIn("holds the run lock", result["error"])
        self.assertEqual(runner.status_view(self.paths, planned)["status"], "Pending")

    def test_gpu_uuid_lock_blocks_another_run(self):
        self.fixture()
        planned = row("gpu-guard")
        gpu = {"index": 0, "uuid": f"GPU-fixture-{self.root.name}"}
        lock = Path(runner.gettempdir()) / "irstd-experiment-runner" / gpu["uuid"].lower()
        with training.run_lock(lock):
            result = runner.launch(planned, self.paths, self.runtime, gpu)
        self.assertEqual(result["status"], "Failed")
        self.assertIn(gpu["uuid"].lower(), result["error"])
        self.assertFalse((Path(self.paths["output_root"]) / "unet").exists())

    def test_checkpoint_completion_reports_and_retry(self):
        planned = row(stage="Smoke", max_epochs=1, authorize_training=True)
        checkpoint = Path(self.paths["checkpoint_root"]) / "unet/smoke/E01/fixture"
        fixture_env = {f"IRSTD_{key.upper()}": value for key, value in self.paths.items()}
        self.fixture("raise RuntimeError('synthetic report failure')")

        def attempt(number, **changes):
            scratch = self.root / f"attempt-{number}"
            scratch.mkdir()
            with ExitStack() as resources:
                return runner.run_one({**planned, **changes}, self.paths, self.runtime, None, scratch, resources)

        with patch.dict(os.environ, fixture_env), patch.object(training, "validate_cuda"), \
                patch.object(training, "load_checkpoint", side_effect=runner.read_json):
            self.assertEqual(attempt(1)["status"], "Failed")
            self.assertFalse((checkpoint / "complete.json").exists())
            self.assertTrue((checkpoint / "last.pt").is_file())
            self.assertEqual(attempt(2)["status"], "Skipped")
            self.fixture()
            Path(self.paths["manifest"]).write_text("changed", encoding="utf-8")
            self.assertIn("manifest differs", attempt(3, resume="required", retry_failed=True)["error"])
            Path(self.paths["manifest"]).write_text("fixture", encoding="utf-8")
            result = attempt(4, resume="required", retry_failed=True)
            self.assertEqual((result["status"], result["action"], result["last_epoch"], result["best_val_f1"]),
                             ("Completed", "resume", 1, 0.25))
            self.assertTrue((checkpoint / "complete.json").is_file())
            self.assertFalse((checkpoint / ".runner-complete.pending.json").exists())
            self.assertEqual(attempt(5, resume="new")["status"], "Skipped")
            self.assertEqual(runner.status_view(self.paths, planned), result)
            # A lost runner status after marker promotion still recovers completion.
            (runner.state_directory(self.paths, planned) / "status.json").unlink()
            self.assertEqual(attempt(6)["status"], "Skipped")
            recovered = runner.status_view(self.paths, planned)
            self.assertEqual(recovered["status"], "Completed")
            (checkpoint / "best.pt").write_text("damaged", encoding="utf-8")
            self.assertEqual(attempt(7)["status"], "Failed")
            self.assertEqual(runner.status_view(self.paths, planned), recovered)

    def test_owner_matches_model_specific_checkpoint_fields(self):
        for model, extra in (
            ("dnanet", {"supervision_weights": [0.25] * 4}),
            ("yolo", {"native_loss": {"box": 7.5}, "native_packages": {"ultralytics": "fixture"}}),
        ):
            with self.subTest(model=model):
                checkpoint = self.root / model
                checkpoint.mkdir()
                config = {"model": model, "run_id": "fixture", "learning_rate": 0.001}
                stored = {**config, "architecture": {}, "initialization": "from_scratch", **extra}
                owner = {"config": stored, "manifest_sha256": "fixture"}
                training.write_json(checkpoint / "run.json", owner)
                self.assertEqual(runner.owner_matches(self.root, checkpoint, config, "fixture"), owner)
                with self.assertRaisesRegex(ValueError, "configuration or manifest differs"):
                    runner.owner_matches(self.root, checkpoint, {**config, "learning_rate": 0.002}, "fixture")

    def test_resume_modes(self):
        action = runner.run_action
        self.assertEqual(action("Pending", "new", False, has_last=False, has_owner=False), "start")
        self.assertEqual(action("Interrupted", "auto", False, has_last=False, has_owner=True), "start")
        self.assertEqual(action("Interrupted", "required", False, has_last=True, has_owner=True), "resume")
        with self.assertRaises(FileNotFoundError):
            action("Interrupted", "required", False, has_last=False, has_owner=True)
        with self.assertRaises(FileExistsError):
            action("Interrupted", "new", False, has_last=True, has_owner=True)

    def test_benchmark_assignment(self):
        notebook = runner.read_json(NOTEBOOKS / "09_Run_Experiments.ipynb")
        cell = next(cell for cell in notebook["cells"] if cell["id"] == "workload-calculation")
        namespace = {"math": math, "product": product}
        exec(compile("".join(cell["source"]), "09_Run_Experiments: Workload Estimation", "exec"), namespace)
        estimate = namespace["estimate_assignment"]
        rows = [row(key) for key in ("a", "b", "c", "d", "e")]
        capacities = {"Local": 4096, "Colab": 16384}
        benchmarks = {
            name: {"expected_epochs": 2, "Local": {"peak_memory_mib": local_memory, "epoch_seconds": local},
                   "Colab": {"peak_memory_mib": 4096, "epoch_seconds": remote}}
            for name, local, remote, local_memory in (
                ("a", 4, 10, 2048), ("b", 5, 3, 2048), ("c", 2, 1, 4097),
                ("d", 3, 2, 4096), ("e", 5, 3, 1024))
        }
        # Use separately measured train and Validation throughput for c / Colab.
        benchmarks["c"].update(train_images=20, validation_images=5)
        benchmarks["c"]["Colab"] = {"peak_memory_mib": 4096, "train_images_per_s": 40,
                                     "validation_images_per_s": 10}
        assignment, times, _ = estimate(rows, benchmarks, capacities, {})
        self.assertEqual(assignment, {"a": "Local", "b": "Colab", "c": "Colab", "d": "Local", "e": "Colab"})
        self.assertEqual(times, {"Local": 14, "Colab": 14})
        assignment, times, _ = estimate(rows, benchmarks, capacities, {"d": "Colab"})
        self.assertEqual(assignment["d"], "Colab")
        self.assertEqual(max(times.values()), 18)
        with self.assertRaisesRegex(ValueError, "No feasible"):
            estimate(rows, benchmarks, capacities, {"c": "Local"})
        assignment, times, _ = estimate(rows, {}, {}, {"b": "Colab"})
        self.assertEqual(assignment["b"], "Colab")
        self.assertEqual(times, {"Local": None, "Colab": None})

    def test_all_source_notebooks_can_be_prepared(self):
        target = self.root / "prepared.ipynb"
        for model, (name, _, experiment, _) in runner.MODELS.items():
            with self.subTest(model=model):
                source = NOTEBOOKS / name
                original = source.read_bytes()
                runner.RunAdapter().prepare(source, target, row(model=model, experiment=experiment))
                for cell in runner.read_json(target)["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        compile("".join(cell["source"]), name, "exec")
                self.assertEqual(source.read_bytes(), original)

    def test_controlled_queue_dry_run_and_adapter_parameters(self):
        queue = runner.ordered_queue(runner.controlled_overfit_rows(), "Local", "Local")
        self.assertEqual(len(queue), 6)
        self.assertEqual([row.get("pos_weight") for row in queue], [1, 1000, 1, 1000, None, None])
        with patch.object(runner, "launch", side_effect=AssertionError("dry run launched a worker")):
            preview = runner.execute_queue(queue, self.paths, self.runtime, None, dry_run=True)
            self.assertEqual([record["status"] for record in preview], ["Pending"] * 6)
        self.assertFalse((Path(self.paths["output_root"]) / "experiment_runner").exists())
        target = self.root / "controlled.ipynb"
        for item in queue:
            source = NOTEBOOKS / runner.MODELS[item["model"]][0]
            boundary = runner.RunAdapter().prepare(source, target, item)
            cells = [cell for cell in runner.read_json(target)["cells"] if cell["cell_type"] == "code"]
            settings = "".join(cells[boundary]["source"])
            self.assertIn("'optimizer_update_limit': 75", settings)
            if "pos_weight" in item:
                self.assertIn(f"'pos_weight': {item['pos_weight']}", settings)
            else:
                self.assertNotIn("pos_weight", settings)
            self.assertEqual(sum("RUNNER_PENDING_COMPLETE" in "".join(cell["source"]) for cell in cells), 2)
        ids = [item["run_id"] for item in queue[:2]]
        with self.assertRaises(ValueError):
            runner.controlled_overfit_rows(continuation_ids=ids[:1])
        continuation = runner.controlled_overfit_rows(continuation_ids=ids)
        for first, second in zip(queue, continuation, strict=False):
            self.assertEqual(first["run_id"], second["run_id"])
            self.assertEqual((second["resume"], second["optimizer_update_limit"]), ("required", 150))
            self.assertNotEqual(runner.state_directory(self.paths, first), runner.state_directory(self.paths, second))

    def test_controlled_phase_artifacts_survive_continuation(self):
        first = runner.controlled_overfit_rows(authorize_training=True)[0]
        continuation = {**first, "optimizer_update_limit": 150, "resume": "required"}
        source = r"""
def run_fixture():
    checkpoint_dir, output = CHECKPOINT_DIR, TRAIN_OUTPUT
    config = dict(TRAINING, architecture={}, initialization="from_scratch")
    checksum = training.manifest_digest(os.environ["IRSTD_MANIFEST"])
    limit = config["optimizer_update_limit"]
    with training.run_lock(checkpoint_dir), training.run_lock(output):
        last = training.open_run(output, checkpoint_dir, config, checksum)
        assert (last["global_optimizer_step"] if last else 0) == limit - 75
        progress = dict(best_epoch=1, best_metric=0.25, early_stopped=False)
        common = dict(config=config, manifest_sha256=checksum, progress=progress)
        training.write_json(checkpoint_dir / "last.pt", dict(common, completed_epoch=limit // 3, global_optimizer_step=limit))
        if last is None:
            training.write_json(checkpoint_dir / "best.pt", dict(common, completed_epoch=1, global_optimizer_step=3))
        prefix = "epoch,global_optimizer_step,val_object_f1,evaluation_label\n"
        history = "".join(f"{epoch},{epoch * 3},0.25,Train subset (Overfit)\n" for epoch in range(1, limit // 3 + 1))
        (output / "history.csv").write_text(prefix + history, encoding="utf-8")
        for name in ("run_metadata.json", "training_profile.json", "efficiency_measurements.json"):
            training.write_json(output / name, {})
        training.write_json(output / "history_metadata.json", {"best_checkpoint_epoch": 1})
        for step in training.OVERFIT_MILESTONES:
            path = output / "diagnostics" / f"step-{step:03d}.json"
            if step <= limit and not path.is_file():
                path.parent.mkdir(exist_ok=True)
                training.write_json(path, {"global_optimizer_step": step, "pilot_authorized": False,
                                           "diagnostic_target_met": step == 75})
        identifier = f"unet/Overfit/E01/{config['run_id']}/best-epoch-1"
        marker = training.completion_path(checkpoint_dir / "complete.json", config)
        training.write_json(marker, dict(progress, checkpoint_id=identifier, global_optimizer_step=limit))

run_fixture()
"""
        self.source.write_text(json.dumps({"cells": [
            {"cell_type": "code", "source": code, "metadata": {}}
            for code in ("import os\nfrom pathlib import Path\nimport training_state as training", CONFIG, source,
                         'evaluation_inputs = {}\nevaluation_reports = {}\n'
                         'assert training.completion_path(CHECKPOINT_DIR / "complete.json", TRAINING).is_file()')
        ]}), encoding="utf-8")
        fixture_env = {f"IRSTD_{key.upper()}": value for key, value in self.paths.items()}

        def attempt(number, item):
            scratch = self.root / f"controlled-{number}"
            scratch.mkdir()
            with ExitStack() as resources:
                return runner.run_one(item, self.paths, self.runtime, None, scratch, resources)

        with patch.dict(os.environ, fixture_env), patch.object(training, "validate_cuda"), \
                patch.object(training, "load_checkpoint", side_effect=runner.read_json):
            result = attempt(1, first)
            self.assertEqual((result["status"], result["global_optimizer_step"]), ("Completed", 75), result)
            checkpoint = Path(result["checkpoint_dir"])
            first_marker = (checkpoint / "complete-075.json").read_bytes()
            continued = attempt(2, continuation)
            self.assertEqual((continued["status"], continued["global_optimizer_step"], continued["action"]),
                             ("Completed", 150, "resume"), continued)
            self.assertEqual(continued["diagnostic_passing_steps"], [75])
            self.assertFalse(continued["pilot_authorized"])
            self.assertEqual((checkpoint / "complete-075.json").read_bytes(), first_marker)
            self.assertTrue((checkpoint / "complete-150.json").is_file())
            self.assertEqual(attempt(3, first)["status"], "Skipped")


if __name__ == "__main__":
    unittest.main()
