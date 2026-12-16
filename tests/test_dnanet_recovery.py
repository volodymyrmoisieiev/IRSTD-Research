"""CPU fixtures for DNANet finalization and Colab runner orchestration."""

import csv
import io
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import BadZipFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import dnanet_extension_colab as colab
import run_experiments as runner
import training_state as training


class DNANetRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = colab.paths_at(self.root / "outputs", self.root / "checkpoints", self.root)
        self.rows = runner.dnanet_extension_rows()
        self.row = self.rows[0]
        self.output, self.checkpoint = runner.extension_paths(self.paths, self.row)
        for directory in (self.output, self.checkpoint):
            directory.mkdir(parents=True)
        self.checksum = "a" * 64
        parent = {"model": "dnanet", "experiment": "E01", "stage": "Pilot", "seed": 2026, "pos_weight": 1.0,
                  "physical_batch_size": 1, "accumulation_steps": 4, "preprocessing": {"input": "IR"},
                  "run_id": self.row["run_id"].removesuffix("-e08"), "max_epochs": 4,
                  "architecture": {"channels": [16, 32]}, "initialization": "from_scratch",
                  "supervision_weights": [0.25] * 4}
        self.config = parent | {"run_id": self.row["run_id"], "max_epochs": 8}
        self.boundary = {key: value for key, value in self.config.items()
                         if key not in {"architecture", "initialization", "supervision_weights"}}
        self.arm = {"run_id": self.row["run_id"], "parent_config": parent, "manifest_sha256": self.checksum}
        self.owner = {"config": self.config, "manifest_sha256": self.checksum, "lineage": self.arm}
        self.write_owner()
        self.paths["project_root"] = str(self.root)
        lineage = self.root / runner.EXTENSION_LINEAGE
        lineage.parent.mkdir(parents=True)
        training.write_json(lineage, {"arms": [self.arm | {"staged_checkpoint_sha256": {}}]})

    def write_owner(self):
        training.write_json(self.checkpoint / "run.json", self.owner)
        training.write_json(self.output / "run_owner.json", self.owner)

    def checkpoint_state(self, config):
        return {"config": config, "manifest_sha256": self.checksum, "schema": training.SCHEMA,
                "model": {"weight": torch.tensor([1.0])}, "completed_epoch": 5,
                "history": [{"epoch": index} for index in range(1, 6)], "progress": {"best_epoch": 5},
                "optimizer": {"state": {0: {key: torch.tensor([0.0]) for key in ("step", "exp_avg", "exp_avg_sq")}}},
                "sampling": {"completed_epoch": 5}, "scheduler": {"last_epoch": 5}, "scaler": {"scale": 128.0},
                "rng": {"python": (1,), "numpy": (1,), "torch_cpu": torch.get_rng_state(),
                        "torch_cuda": [torch.tensor([0], dtype=torch.uint8)]}}

    def test_extension_export_uses_full_verified_owner_configuration(self):
        rows = [{"epoch": epoch, "val_object_f1": 0.5, "evaluation_label": "Validation", "train_images": 512,
                 "val_images": 128, "train_order_sha256": "0" * 64, "global_optimizer_step": 128 * epoch,
                 "amp_overflows": 0} for epoch in range(1, 9)]
        with (self.output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        state = self.checkpoint_state(self.config)
        # The historical runner rejected the first valid child snapshot at the resolver boundary.
        with self.assertRaisesRegex(ValueError, "configuration or manifest"):
            training.validate_checkpoint(state, self.boundary, self.checksum)
        for name in ("last.pt", "best.pt", *(f"epoch-{epoch:02d}.pt" for epoch in range(5, 9))):
            (self.checkpoint / name).write_bytes(b"placeholder")
        for name in ("training_profile.json", "efficiency_measurements.json"):
            training.write_json(self.output / name, {})
        sampling = {"train_ids": list(range(512)), "validation_ids": list(range(128)),
                    "initial_model_sha256": "b" * 64}
        training.write_json(self.output / "run_metadata.json", {"sampling": sampling})
        training.write_json(self.output / "history_metadata.json", {"best_checkpoint_epoch": 1})
        marker = self.checkpoint / ".runner-complete.pending.json"
        checkpoint_id = f"dnanet/Pilot/E01/{self.row['run_id']}/best-epoch-1"
        training.write_json(marker, {"checkpoint_id": checkpoint_id, "global_optimizer_step": 1024,
                                     "best_epoch": 1, "best_metric": 0.5, "early_stopped": False})
        validation = self.output / "validation"
        validation.mkdir()
        point = {"checkpoint_id": checkpoint_id}
        training.write_json(validation / "operating_point.json", point)
        training.write_json(validation / "evaluation_metadata.json",
                            {"checkpoint_id": checkpoint_id, "operating_point": point, "split": "Validation"})
        for name in ("common_fppi_points.csv", "object_detection.csv"):
            (validation / name).write_text("fixture", encoding="utf-8")

        def verify_exports(output, checkpoint, config, checksum, rows, **kwargs):
            training.validate_checkpoint(state, config, checksum)
            self.assertEqual(config, self.owner["config"])

        def load(path):
            return {"config": self.config, "manifest_sha256": self.checksum,
                    "completed_epoch": 8 if path.name == "last.pt" else 1, "progress": {"best_metric": 0.5}}

        with (patch.object(runner, "verify_extension_exports", side_effect=verify_exports) as verify,
              patch.object(runner, "verify_extension_report"), patch.object(training, "load_checkpoint", side_effect=load)):
            result = runner.artifacts(self.output, self.checkpoint, self.boundary, self.checksum, marker)
        self.assertEqual(result["global_optimizer_step"], 1024)
        verify.assert_called_once()

    def test_full_configuration_keeps_parent_child_lineage_strict(self):
        owner, arm = runner.verify_extension_owner(
            self.paths, self.row, self.output, self.checkpoint, self.boundary, self.checksum
        )
        self.assertEqual(arm["parent_config"]["max_epochs"], 4)
        self.assertEqual(owner["config"]["max_epochs"], 8)
        self.assertEqual(arm["parent_config"]["run_id"] + "-e08", owner["config"]["run_id"])
        self.owner["config"] = self.config | {"architecture": {"channels": [64]}}
        self.write_owner()
        with self.assertRaisesRegex(ValueError, "lineage"):
            runner.verify_extension_owner(self.paths, self.row, self.output, self.checkpoint, self.boundary, self.checksum)

    def test_child_snapshot_load_rejects_incompatible_identity_and_manifest(self):
        snapshot = self.checkpoint / "epoch-05.pt"
        torch.save(self.checkpoint_state(self.config | {"runtime": "colab", "workers": 0}), snapshot)
        self.assertEqual(runner.load_extension_checkpoint(snapshot, self.config, self.checksum)["completed_epoch"], 5)
        for config, checksum in ((self.config | {"max_epochs": 4}, self.checksum),
                                 (self.config | {"pos_weight": 1000}, self.checksum),
                                 (self.config | {"seed": 2027}, self.checksum), (self.config, "b" * 64)):
            with self.subTest(config=config, checksum=checksum), self.assertRaisesRegex(ValueError, "epoch-05.pt"):
                runner.load_extension_checkpoint(snapshot, config, checksum)

    def test_corrupted_and_incomplete_checkpoints_fail(self):
        snapshot = self.checkpoint / "epoch-05.pt"
        snapshot.write_bytes(b"truncated")
        with self.assertRaises(BadZipFile):
            runner.load_extension_checkpoint(snapshot, self.config, self.checksum)
        state = self.checkpoint_state(self.config)
        torch.save(state | {"scaler": {}}, snapshot)
        with self.assertRaisesRegex(ValueError, "payload"):
            runner.load_extension_checkpoint(snapshot, self.config, self.checksum)
        torch.save(state | {"history": [{"epoch": 1}, {"epoch": 1}]}, snapshot)
        with self.assertRaisesRegex(ValueError, "history"):
            runner.load_extension_checkpoint(snapshot, self.config, self.checksum)
        torch.save(state, snapshot)
        contents = snapshot.read_bytes()
        snapshot.write_bytes(contents.replace(b"scaler", b"scaled", 1))
        with self.assertRaisesRegex(ValueError, "CRC"):
            runner.load_extension_checkpoint(snapshot, self.config, self.checksum)

    def test_finalization_is_explicit_zero_work_and_repeatable(self):
        manifest = self.root / "manifest.csv"
        manifest.write_text("frozen", encoding="utf-8")
        self.paths["manifest"] = str(manifest)
        pending = self.checkpoint / ".runner-complete.pending.json"
        marker = self.checkpoint / "complete.json"
        pending.write_bytes(b"verified marker")
        last = self.checkpoint / "last.pt"
        last.write_bytes(b"checkpoint contents")
        initial = {"action": "finalize", "artifacts": {"global_optimizer_step": 1024}}
        with (patch.object(runner, "inspect_extension_run", side_effect=[initial, {"action": "skip"}]),
              patch.object(runner, "execute_cells") as notebook, patch.object(torch.optim.AdamW, "step") as step):
            first = runner.finalize_extension_run(self.row, self.paths)
            status_path = runner.state_directory(self.paths, self.row) / "status.json"
            status_bytes = status_path.read_bytes()
            second = runner.finalize_extension_run(self.row, self.paths)
        self.assertEqual((first["action"], second["action"]), ("finalized", "skip"))
        self.assertEqual(status_bytes, status_path.read_bytes())
        self.assertEqual(marker.read_bytes(), b"verified marker")
        self.assertFalse(pending.exists())
        self.assertEqual(last.read_bytes(), b"checkpoint contents")
        self.assertEqual(runner.read_json(status_path)["recovery_optimizer_updates"], 0)
        notebook.assert_not_called()
        step.assert_not_called()

    def test_finalization_leaves_pending_marker_after_failed_verification(self):
        pending = self.checkpoint / ".runner-complete.pending.json"
        pending.write_bytes(b"marker")
        with (patch.object(runner, "inspect_extension_run", side_effect=ValueError("bad report")),
              self.assertRaisesRegex(ValueError, "bad report")):
            runner.finalize_extension_run(self.row, self.paths)
        self.assertEqual(pending.read_bytes(), b"marker")
        self.assertFalse((self.checkpoint / "complete.json").exists())

    def test_continuation_launches_only_weighted_from_verified_resume(self):
        restored = {"completed_epoch": 4, "optimizer_step": 512, "next_epoch": 5}
        weighted = {"status": "Pending", "action": "resume", **restored}
        with (patch.object(runner, "current_environment", return_value="Colab"),
              patch.object(runner, "verify_paths"), patch.object(torch, "set_num_threads"),
              patch.object(colab, "inspect_runs", return_value=[{"action": "skip"}, weighted]),
              patch.object(colab, "weighted_preflight", return_value=({}, {"name": "fixture"}, restored)) as preflight,
              patch.object(runner, "execute_queue", return_value=[{"status": "Completed"}]) as execute,
              patch.object(colab, "publish_pair") as publish):
            colab.recovery_launch(self.root, mode="preflight", colab=True)
            execute.assert_not_called()
            publish.assert_not_called()
            with self.assertRaises(PermissionError):
                colab.recovery_launch(self.root, mode="train", colab=True)
            colab.recovery_launch(self.root, mode="train", colab=True, authorize_training=True)
        self.assertEqual(preflight.call_count, 2)
        weighted_row, = execute.call_args.args[0]
        self.assertEqual(weighted_row, self.rows[1] | {"authorize_training": True})
        self.assertEqual(weighted_row["resume"], "required")
        self.assertEqual(weighted_row["max_epochs"], 8)
        publish.assert_called_once()

    def test_continuation_holds_at_target_or_without_finalized_control(self):
        for states in ([{"action": "finalize"}, {"action": "resume"}],
                       [{"action": "skip"}, {"action": "review_missing_reports"}]):
            with (patch.object(runner, "current_environment", return_value="Colab"),
                  patch.object(runner, "verify_paths"), patch.object(torch, "set_num_threads"),
                  patch.object(colab, "inspect_runs", return_value=states),
                  patch.object(runner, "execute_queue") as execute, self.assertRaises(RuntimeError)):
                colab.recovery_launch(self.root, mode="train", colab=True, authorize_training=True)
            execute.assert_not_called()

    def test_pair_marker_requires_both_verified_runs_and_matching_order(self):
        completed = {"action": "skip", "status": "Completed", "optimizer_step": 1024, "completed_epoch": 8}
        pending = {"action": "resume", "status": "Pending", "optimizer_step": 512, "completed_epoch": 4}
        marker = self.root / "pair_complete.json"
        order = [{"train_order_sha256": str(i)} for i in range(8)]
        with (patch.object(runner, "inspect_extension_run", side_effect=[completed, pending]),
              patch.object(runner, "read_rows", return_value=order), self.assertRaisesRegex(RuntimeError, "incomplete")):
            colab.publish_pair(self.rows, self.paths, self.root)
        self.assertFalse(marker.exists())
        with (patch.object(runner, "inspect_extension_run", return_value=completed),
              patch.object(runner, "read_rows", side_effect=[order, order[::-1]]), self.assertRaisesRegex(ValueError, "order")):
            colab.publish_pair(self.rows, self.paths, self.root)
        self.assertFalse(marker.exists())
        with (patch.object(runner, "inspect_extension_run", return_value=completed),
              patch.object(runner, "read_rows", return_value=order)):
            colab.publish_pair(self.rows, self.paths, self.root)
            original = marker.read_bytes()
            colab.publish_pair(self.rows, self.paths, self.root)
        self.assertEqual(marker.read_bytes(), original)

    def test_worker_progress_is_bounded_and_traceback_is_visible_and_persisted(self):
        log = self.root / "worker.log"
        details = (
            "print('RUN CONFIG fixture')\n"
            "for i in range(100): print(f'Train: {i}% {i}/100 [00:00<00:17]', end='\\r')\n"
            "print('Validation: 25% 32/128 [00:03<00:09]')\n"
            "print('Epoch 5/8 | Train loss 0.2 | Validation loss 0.3 | optimizer step 640')\n"
            "raise ValueError('worker fixture traceback')\n"
        )
        shown = io.StringIO()
        with (log.open("w", encoding="utf-8") as stream,
              subprocess.Popen([sys.executable, "-B", "-u", "-c", details], stdout=stream,
                               stderr=subprocess.STDOUT) as child, redirect_stdout(shown)):
            code = runner.wait_for_worker(child, log, "fixture")
        self.assertEqual(code, 1)
        for value in ("RUN CONFIG", "validation", "ETA 00:09", "last.pt saved", "Traceback", "worker fixture traceback"):
            self.assertIn(value, shown.getvalue())
        text = log.read_text(encoding="utf-8")
        self.assertEqual(text.count("Train:"), 100)
        self.assertIn("worker fixture traceback", text)
        self.assertLess(len(shown.getvalue().splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
