"""Test generic min-max preprocessing on synthetic numerical arrays."""

import random
import unittest

import numpy as np

from routability_ir_drop_prediction.preprocess_scripts.generate_training_set import (
    resize_cv2,
    std,
)


class TestNormalization(unittest.TestCase):
    def test_constant_features(self):
        for dtype in (np.float32, np.float64, np.int16):
            for value in (-4, 0, 7):
                with self.subTest(dtype=dtype, value=value):
                    source = np.full((3, 5), value, dtype=dtype)
                    with np.errstate(divide='raise', invalid='raise'):
                        actual = std(source)
                    self.assertEqual(actual.shape, source.shape)
                    self.assertEqual(actual.dtype, source.dtype)
                    self.assertTrue(np.isfinite(actual).all())
                    np.testing.assert_array_equal(actual, np.zeros_like(source))
                    np.testing.assert_array_equal(source, value)

    def test_nonconstant_with_zero_maximum(self):
        source = np.array([[-3., -1.5, 0.], [-3., -2., -1.]])
        expected = np.array([[0., .5, 1.], [0., 1. / 3., 2. / 3.]])
        np.testing.assert_allclose(std(source), expected)

    def test_actual_resize_pipeline_constant(self):
        source = np.full((256, 256), 3.0, dtype=np.float32)
        resized = resize_cv2(source)
        with np.errstate(divide='raise', invalid='raise'):
            output = std(resized)
        np.testing.assert_array_equal(output, np.zeros_like(resized))

    def test_independent_scalar_oracle_and_input_preservation(self):
        rng = random.Random(30419)
        for shift in (-100, 0, 100):
            for trial in range(12):
                # Force distinct extrema; expected values use Python scalar math.
                values = [shift, shift + 20] + [shift + rng.randrange(21) for _ in range(10)]
                source = np.array(values, dtype=np.float64).reshape(3, 4)
                expected = [(value - min(values)) / (max(values) - min(values))
                            for value in values]
                with self.subTest(shift=shift, trial=trial):
                    actual = std(source)
                    np.testing.assert_allclose(actual.ravel(), expected)
                    np.testing.assert_array_equal(source.ravel(), values)
                    self.assertEqual(actual.min(), 0.)
                    self.assertEqual(actual.max(), 1.)


if __name__ == '__main__':
    unittest.main()
