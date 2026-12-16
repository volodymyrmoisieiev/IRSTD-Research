"""Checks for spatial alignment and tiny, multiple-object annotations."""
import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class PreprocessingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "02_Preprocessing.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        namespace = {}
        # Load the notebook functions without running its data and output cells.
        for index, cell in enumerate(notebook["cells"], 1):
            if cell["cell_type"] != "code":
                continue
            filename = f"{path}: cell {index}"
            tree = ast.parse("".join(cell["source"]), filename=filename)
            tree.body = [statement for statement in tree.body
                         if isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
            exec(compile(tree, filename, "exec"), namespace)
        cls.notebook = SimpleNamespace(**namespace)

    def setUp(self):
        self.image = np.full((12, 18), 40, dtype=np.uint8)
        self.mask = np.zeros((12, 18), dtype=np.uint8)
        self.mask[2, 3] = 255
        self.mask[8:10, 13:15] = 255
        self.config = {
            "replicate_rgb": False,
            "contrast_radius": 7,
            "contrast_scale": 0.15,
            "svd_downsample": 2,
            "svd_rank": 2,
            "residual_scale": 0.15,
            "target_size": None,
            "allow_downscale": False,
        }

    def test_original_and_three_channel_alignment(self):
        preprocess = self.notebook.preprocess
        baseline, mask_a = preprocess(self.image, self.mask, mode="original", **self.config)
        enhanced, mask_b = preprocess(self.image, self.mask, mode="contrast_lowrank", **self.config)
        self.assertEqual(baseline.shape, (12, 18, 1))
        rgb_config = {**self.config, "replicate_rgb": True}
        replicated, _ = preprocess(self.image, self.mask, mode="original", **rgb_config)
        self.assertEqual(replicated.shape, (12, 18, 3))
        np.testing.assert_array_equal(replicated[..., 0], replicated[..., 2])
        self.assertEqual(enhanced.shape, (12, 18, 3))
        np.testing.assert_array_equal(baseline[..., 0], enhanced[..., 0])
        np.testing.assert_array_equal(mask_a, mask_b)
        self.assertEqual(int(mask_b.sum()), 5)

    def test_components_keep_one_pixel_object(self):
        boxes = self.notebook.mask_to_boxes(self.mask)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]["area"], 1)
        self.assertEqual(boxes[0]["width"], 1)
        self.assertEqual(len(self.notebook.yolo_lines(self.mask)), 2)

    def test_padding_keeps_mask_and_rejects_downscale(self):
        resize_and_pad = self.notebook.resize_and_pad
        padded, mask = resize_and_pad(self.image.astype(np.float32), self.mask, (36, 24))
        self.assertEqual(padded.shape, mask.shape)
        self.assertEqual(int(mask.sum()), 5 * 4 * 255)
        resize_config = {**self.config, "target_size": (36, 24)}
        channels, binary = self.notebook.preprocess(
            self.image, self.mask, mode="contrast_lowrank", **resize_config
        )
        self.assertEqual(channels.shape, (24, 36, 3))
        self.assertEqual(int(binary.sum()), 5 * 4)
        with self.assertRaises(ValueError):
            resize_and_pad(self.image.astype(np.float32), self.mask, (9, 6))


if __name__ == "__main__":
    unittest.main()
