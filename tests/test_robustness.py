"""Small tests for the corruption helpers in src/robustness.py.

These check that the functions keep the image shape and return valid pixel
values. They do not load the model or run the full test set.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from robustness import (
    build_conditions,
    change_brightness,
    change_contrast,
    gaussian_blur,
    gaussian_noise,
    to_model_input,
)


class CorruptionShapeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.images = rng.integers(0, 256, size=(4, 28, 28, 3), dtype=np.uint8)

    def assert_valid_float_images(self, result):
        self.assertEqual(result.shape, self.images.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_to_model_input(self):
        result = to_model_input(self.images)
        self.assert_valid_float_images(result)
        np.testing.assert_allclose(result, self.images.astype(np.float32) / 255.0)

    def test_gaussian_blur_keeps_shape(self):
        result = gaussian_blur(self.images, 0.5)
        self.assert_valid_float_images(result)
        self.assertFalse(np.array_equal(result, to_model_input(self.images)))

    def test_gaussian_noise_keeps_shape_and_is_repeatable(self):
        first = gaussian_noise(self.images, 0.05, seed=42)
        second = gaussian_noise(self.images, 0.05, seed=42)
        other_seed = gaussian_noise(self.images, 0.05, seed=7)

        self.assert_valid_float_images(first)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other_seed))

    def test_brightness_keeps_shape_and_scales_pixels(self):
        result = change_brightness(self.images, 0.5)
        self.assert_valid_float_images(result)
        expected = np.clip(self.images.astype(np.float32) / 255.0 * 0.5, 0.0, 1.0)
        np.testing.assert_allclose(result, expected)

    def test_contrast_keeps_shape_in_both_directions(self):
        for factor in (0.5, 0.9, 1.1, 1.5):
            with self.subTest(factor=factor):
                result = change_contrast(self.images, factor)
                self.assert_valid_float_images(result)

    def test_contrast_leaves_a_constant_patch_unchanged(self):
        constant = np.full((1, 28, 28, 3), 128, dtype=np.uint8)
        result = change_contrast(constant, 1.5)
        self.assertEqual(result.shape, constant.shape)
        np.testing.assert_allclose(result, 128 / 255.0, atol=1e-6)

    def test_build_conditions(self):
        conditions = build_conditions()
        self.assertEqual(len(conditions), 19)
        names = [condition["name"] for condition in conditions]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(conditions[0]["name"], "clean")
        # The clean condition is just the normal 0-1 scaling.
        clean = conditions[0]["corrupt"](self.images)
        self.assert_valid_float_images(clean)


if __name__ == "__main__":
    unittest.main()
