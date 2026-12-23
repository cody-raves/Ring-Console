"""Synthetic WE R3 heading checks: no maps, replays or saved labels."""
import unittest

import numpy as np

from ring_console import terrain_heading as heading


class TerrainHeadingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = np.array([[[477, 677, 398], [677, 677, 195]],
                               [[527, 677, 398], [677, 677, 195]],
                               [[477, 677, 398], [677, 677, 195]]], dtype=float)
        self.pred = np.array([[750, 677, 120], [752, 677, 120], [677, 677, 120]], dtype=float)
        # A horizontal boundary through the current center. South is clear.
        y = np.arange(1355, dtype=np.float32) - 677
        self.clear = np.broadcast_to(y.clip(min=0)[:, None], (1355, 1355)).copy()

    def test_uniform_clearance_and_symmetric_corridors_do_not_pick_a_side(self):
        for terrain in (np.zeros_like(self.clear), np.full_like(self.clear, 100),
                        self.clear + self.clear[::-1]):
            result = heading.correct(self.pairs, self.pred, terrain)
            np.testing.assert_allclose(result, self.pred, rtol=0, atol=1e-8)

    def test_mirroring_open_side_reverses_bias(self):
        south = heading.correct(self.pairs, self.pred, self.clear)
        north = heading.correct(self.pairs, self.pred, self.clear[::-1])
        self.assertGreater(south[0, 1], 677)
        self.assertLess(north[0, 1], 677)
        np.testing.assert_allclose(south[:, 0], north[:, 0], rtol=0, atol=1e-8)
        np.testing.assert_allclose(south[:, 1] - 677, 677 - north[:, 1], rtol=0, atol=1e-8)

    def test_only_heading_changes_including_tangent_and_zero_travel(self):
        result = heading.correct(self.pairs, self.pred, self.clear)
        self.assertEqual(result.shape, self.pred.shape)
        self.assertTrue(np.isfinite(result).all())
        parent = self.pairs[:, 1]
        before = np.linalg.norm(self.pred[:, :2] - parent[:, :2], axis=1)
        after = np.linalg.norm(result[:, :2] - parent[:, :2], axis=1)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(result[:, 2], self.pred[:, 2])
        self.assertTrue(np.all(after + result[:, 2] <= parent[:, 2] + 1e-8))
        np.testing.assert_array_equal(result[-1], self.pred[-1])

    def test_batch_predictions_are_independent_and_inputs_unchanged(self):
        inputs = (self.pairs, self.pred, self.clear)
        originals = [a.copy() for a in inputs]
        result = heading.correct(*inputs)
        for i in range(len(result)):
            single = heading.correct(self.pairs[i:i+1], self.pred[i:i+1], self.clear)
            np.testing.assert_allclose(single, result[i:i+1], rtol=0, atol=1e-8)
        for a, b in zip(inputs, originals):
            np.testing.assert_array_equal(a, b)

    def test_reject_malformed_batches_and_maps(self):
        x, p, c = self.pairs, self.pred, self.clear
        for args in ((x[0], p, c), (x[:, :1], p, c), (x[:0], p[:0], c), (x, p[0], c),
                     (x, p[:, :2], c), (x, p[:1], c), (x, p, c[:-1]), (x, p, c[:, :, None])):
            with self.subTest(shapes=[a.shape for a in args]), self.assertRaises(ValueError):
                heading.correct(*args)

    def test_reject_nonfinite_values_negative_clearance_and_bad_geometry(self):
        for index, pos, value in ((0, (0, 0, 0), np.nan), (1, (0, 1), np.inf),
                                  (2, (0, 0), np.nan), (2, (0, 0), -1),
                                  (0, (0, 0, 2), 195), (0, (0, 1, 2), 0),
                                  (1, (0, 2), 195), (1, (0, 2), 0), (1, (0, 0), 900)):
            args = [self.pairs, self.pred, self.clear]
            args[index] = args[index].copy()
            args[index][pos] = value
            with self.subTest(index=index, pos=pos, value=value), self.assertRaises(ValueError):
                heading.correct(*args)
