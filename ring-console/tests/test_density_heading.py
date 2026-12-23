"""Synthetic tests for the offline R3 density adjustment."""
import unittest

import numpy as np

from ring_console import density_heading


class DensityHeadingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = np.array([[[500, 600, 398], [600, 600, 195]]] * 3, dtype=float)
        self.calls = np.array([[660, 600, 120], [675, 600, 120], [600, 600, 120]], dtype=float)
        self.history = np.array([[[500, 600, 398], [600, 600, 195], [660, 600, 120]]], dtype=float)

    def test_log_density_difference_at_step_midpoint(self):
        result = density_heading.correct(self.pairs, self.calls, self.history)
        # The parent and destination lie +/- 30 px from the first midpoint.
        w = np.exp(-.5 * (30 / 120)**2)
        correction = .25 * 75 * (60 / 120) * w / (.15 + w)
        np.testing.assert_allclose(result[0], [660 + correction, 600, 120], rtol=0, atol=1e-9)
        self.assertGreater(result[2, 0], 600)
        self.assertEqual(result[2, 1], 600)

    def test_equal_densities_cancel_and_tangencies_remain_contained(self):
        opposite = self.history.copy()
        opposite[:, 1:, :2] = self.history[:, 1:, :2][:, ::-1]
        balanced = np.concatenate([self.history, opposite])
        np.testing.assert_allclose(density_heading.correct(self.pairs, self.calls, balanced), self.calls)
        result = density_heading.correct(self.pairs, self.calls, self.history)
        np.testing.assert_allclose(result[1], self.calls[1])
        np.testing.assert_array_equal(result[:, 2], self.calls[:, 2])
        travel = np.linalg.norm(result[:, :2] - self.pairs[:, 1, :2], axis=1)
        self.assertTrue(np.all(travel + result[:, 2] <= self.pairs[:, 1, 2] + 1e-9))

    def test_independent_rows_and_no_input_mutation(self):
        args = self.pairs, self.calls, self.history
        original = [arg.copy() for arg in args]
        result = density_heading.correct(*args)
        for i in range(len(result)):
            single = density_heading.correct(self.pairs[i:i+1], self.calls[i:i+1], self.history)
            np.testing.assert_allclose(single, result[i:i+1])
        self.assertFalse(np.shares_memory(result, self.calls))
        for actual, expected in zip(args, original):
            np.testing.assert_array_equal(actual, expected)

    def test_rejects_misaligned_rows_and_extra_reveals(self):
        x, p, h = self.pairs, self.calls, self.history
        for args in ((x[:0], p[:0], h), (x[0], p, h), (x, p[1:], h), (x, p[:, :2], h),
                     (x, p, h[:0]), (x, p, h[:, :2]), (x, p, np.repeat(h, 2, axis=1))):
            with self.subTest(shapes=[a.shape for a in args]), self.assertRaises(ValueError):
                density_heading.correct(*args)

    def test_rejects_nonfinite_and_invalid_geometry(self):
        for index, pos, value in ((0, (0, 1, 0), np.inf), (0, (0, 1, 0), -1),
                                  (0, (0, 0, 2), 195), (1, (1, 0), 680), (1, (0, 2), 0),
                                  (1, (0, 2), 195), (1, (0, 1), np.nan), (2, (0, 0, 1), np.nan),
                                  (2, (0, 2, 2), 200), (2, (0, 2, 2), 0), (2, (0, 2, 0), 1355)):
            args = [self.pairs.copy(), self.calls.copy(), self.history.copy()]
            args[index][pos] = value
            with self.subTest(index=index, pos=pos, value=value), self.assertRaises(ValueError):
                density_heading.correct(*args)
