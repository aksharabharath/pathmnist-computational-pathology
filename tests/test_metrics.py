"""Small tests for the metric helpers in src/train_baseline.py."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_baseline import CLASS_NAMES, compute_metrics, save_confusion_matrix


class ComputeMetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        y_true = np.arange(len(CLASS_NAMES))
        y_pred = y_true.copy()
        metrics = compute_metrics(y_true, y_pred)

        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(len(metrics["precision"]), len(CLASS_NAMES))
        self.assertEqual(len(metrics["recall"]), len(CLASS_NAMES))
        self.assertEqual(len(metrics["f1"]), len(CLASS_NAMES))
        self.assertEqual(metrics["support"], [1] * len(CLASS_NAMES))

        cm = np.array(metrics["confusion_matrix"])
        self.assertEqual(cm.shape, (len(CLASS_NAMES), len(CLASS_NAMES)))
        np.testing.assert_array_equal(cm, np.eye(len(CLASS_NAMES), dtype=int))

    def test_known_small_example(self):
        # Class 0: one correct, one wrong. Class 1: one correct, one wrong.
        # The wrong prediction for class 1 is class 2, which was never true.
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 2])
        metrics = compute_metrics(y_true, y_pred)

        self.assertAlmostEqual(metrics["accuracy"], 0.5)

        self.assertAlmostEqual(metrics["precision"][0], 1.0)
        self.assertAlmostEqual(metrics["recall"][0], 0.5)
        self.assertAlmostEqual(metrics["f1"][0], 2 / 3)

        self.assertAlmostEqual(metrics["precision"][1], 0.5)
        self.assertAlmostEqual(metrics["recall"][1], 0.5)
        self.assertAlmostEqual(metrics["f1"][1], 0.5)

        # Class 2 was predicted once but never true, so precision, recall, F1 are 0.
        self.assertAlmostEqual(metrics["precision"][2], 0.0)
        self.assertAlmostEqual(metrics["recall"][2], 0.0)
        self.assertAlmostEqual(metrics["f1"][2], 0.0)

        # The other six classes have no support and should score 0.
        self.assertEqual(metrics["f1"][3:], [0.0] * 6)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.5) / len(CLASS_NAMES))

        cm = np.array(metrics["confusion_matrix"])
        self.assertEqual(cm.sum(), len(y_true))
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 1], 1)
        self.assertEqual(cm[1, 2], 1)
        self.assertEqual(metrics["support"], [2, 2, 0, 0, 0, 0, 0, 0, 0])

    def test_save_confusion_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "confusion_matrix.csv"
            save_confusion_matrix(path, np.eye(len(CLASS_NAMES), dtype=int))
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), len(CLASS_NAMES) + 1)
            self.assertTrue(lines[0].startswith("actual \\ predicted"))
            for class_name in CLASS_NAMES:
                self.assertTrue(any(line.startswith(class_name + ",") for line in lines[1:]))


if __name__ == "__main__":
    unittest.main()
