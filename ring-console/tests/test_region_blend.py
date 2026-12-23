"""Synthetic tests for the offline transfer experiment."""
import unittest

import numpy as np

from ring_console import region_blend as transfer


class RegionBlendTests(unittest.TestCase):
    def test_weight_uses_nearest_parent_only_and_blends_radius(self):
        public = np.zeros((2, 5, 3))
        extra = public.copy()
        public[0, 2, 0] = 900
        extra[:, 2, 0] = [15, 900]
        points = [[0, 0], [7.5, 0], [15, 0]]
        w = transfer.weight(public, extra, 4, points)
        self.assertEqual(w.shape, (3, 1))
        np.testing.assert_allclose(w[:, 0], (2/3)/(1 + np.exp([1., 0., -1.])))
        base = np.tile([10., 20., 40.], (3, 1))
        shifted = base + [3., -6., 1.5]
        calls = transfer.blend(public, extra, 4, points, base, shifted)
        np.testing.assert_allclose(calls[1], [11., 18., 40.5])
        np.testing.assert_array_equal(base[1], [10., 20., 40.])
        np.testing.assert_allclose(transfer.weight(public, extra, 5, points), 1/3)

    def test_invalid_inputs(self):
        paths = np.zeros((2, 5, 3))
        for bank, target, points in ((paths, 6, [[0, 0]]), (paths[:0], 3, [[0, 0]]),
                                     (paths[:, :3], 4, [[0, 0]]), (paths, 5, [[np.nan, 0]])):
            with self.assertRaises(ValueError):
                transfer.weight(paths, bank, target, points)
        with self.assertRaises(ValueError):
            transfer.blend(paths, paths, 3, [[0, 0]], np.ones((1, 3)), np.ones((2, 3)))

    def test_favors_public_and_ignores_later_circles(self):
        public = np.zeros((2, 5, 3))
        extra = public.copy()
        extra[:, 1, 0] = 300
        p = [[0, 0], [300, 0]]
        w = transfer.weight(public, extra, 3, p)
        self.assertLess(w[0, 0], .001)
        self.assertAlmostEqual(w[1, 0], 2/3, places=5)
        public[:, 2:] = 500.
        extra[:, 2:] = -100.
        np.testing.assert_array_equal(w, transfer.weight(public, extra, 3, p))
