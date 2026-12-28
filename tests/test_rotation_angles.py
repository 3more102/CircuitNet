"""Regression tests for the standalone spatial augmentation transform."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

# Import the actual transform without importing unrelated training models.
path = Path(__file__).resolve().parents[1] / 'routability_ir_drop_prediction/datasets/augmentation.py'
spec = importlib.util.spec_from_file_location('augmentation', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Rotation = module.Rotation


class RotationAnglesTest(unittest.TestCase):
    def setUp(self):
        self.state = np.random.get_state()
        self.feature = np.arange(12).reshape(3, 4)
        self.label = self.feature + 100

    def tearDown(self):
        np.random.set_state(self.state)

    def test_all_nonzero_orientations_are_sampled(self):
        np.random.seed(42)
        transform = Rotation(rotate_ratio=1.0)
        # Explicit geometry, independent of rot90: clockwise 90, 180, 270.
        expected = [self.feature[::-1].T, self.feature[::-1, ::-1], self.feature.T[::-1]]
        counts = [0, 0, 0]
        for _ in range(300):
            result = transform({'feature': self.feature, 'label': self.label})
            matches = [i for i, arr in enumerate(expected) if np.array_equal(result['feature'], arr)]
            self.assertEqual(len(matches), 1)
            counts[matches[0]] += 1
            np.testing.assert_array_equal(result['label'], expected[matches[0]] + 100)
            self.assertTrue(result['feature'].flags.c_contiguous)
            self.assertTrue(result['label'].flags.c_contiguous)
        # A fixed seed makes this broad distribution check deterministic.
        self.assertTrue(all(70 <= count <= 130 for count in counts), counts)

    def test_zero_ratio_preserves_both_arrays(self):
        np.random.seed(8)
        transform = Rotation(rotate_ratio=0.0)
        for _ in range(12):
            data = {'feature': self.feature, 'label': self.label}
            result = transform(data)
            self.assertIs(result, data)
            self.assertIs(result['feature'], self.feature)
            self.assertIs(result['label'], self.label)

    def test_intermediate_ratio_and_shared_axes(self):
        np.random.seed(7)
        feature = self.feature[np.newaxis, :, :]
        label = self.label[:, :, np.newaxis]
        transform = Rotation(rotate_ratio=0.5, axis={'feature': (1, 2), 'label': (0, 1)})
        counts = [0, 0, 0, 0]
        expected = [self.feature, self.feature[::-1].T, self.feature[::-1, ::-1], self.feature.T[::-1]]
        for _ in range(400):
            result = transform({'feature': feature, 'label': label})
            matches = [i for i, arr in enumerate(expected) if np.array_equal(result['feature'][0], arr)]
            self.assertEqual(len(matches), 1)
            counts[matches[0]] += 1
            np.testing.assert_array_equal(result['label'][..., 0], expected[matches[0]] + 100)
        self.assertTrue(150 <= counts[0] <= 250, counts)
        self.assertTrue(all(35 <= count <= 100 for count in counts[1:]), counts)


if __name__ == '__main__':
    unittest.main()
