"""Synthetic one-step forecasts. No replay files or map layers required."""
import unittest

import numpy as np

from ring_console.direction_field import fit_predict


class DirectionFieldTests(unittest.TestCase):
    def setUp(self):
        # The first two parents are equally close to the first query but pull
        # opposite ways. Input order must not decide which direction wins.
        self.history = np.array([
            [[360, 400, 180], [410, 400, 100], [450, 400, 50]],
            [[440, 400, 180], [390, 400, 100], [350, 400, 50]],
            [[350, 470, 180], [405, 440, 100], [370, 470, 50]],
        ], dtype=float)
        self.pairs = np.array([
            [[400, 450, 180], [400, 400, 100]],
            [[677.5, 677.5, 150], [677.5, 677.5, 75]],
            [[970, 1000, 240], [1090, 1000, 120]],
            [[310, 410, 200], [412, 409, 85]],
        ])

    def test_batch_shape_finite_contained_and_late_radius(self):
        for key in ("SP", "WE"):
            for target in (3, 4, 5):
                with self.subTest(key=key, target=target):
                    predictions = fit_predict(key, target, self.history, self.pairs)
                    self.assertEqual(predictions.shape, (len(self.pairs), 3))
                    self.assertTrue(np.isfinite(predictions).all())
                    parent = self.pairs[:, 1]
                    travel = np.linalg.norm(predictions[:, :2] - parent[:, :2], axis=1)
                    self.assertTrue(np.all(travel + predictions[:, 2] <= parent[:, 2] + 1e-8))
                    np.testing.assert_allclose(predictions[:, 2], parent[:, 2] / 2)

    def test_r3_uses_training_median_of_ratios_not_ratio_of_medians(self):
        for key, median in (("SP", .54), ("WE", .61)):
            with self.subTest(key=key):
                history = self.history.copy()
                history[:, 1, 2] = [100, 120, 90]
                history[:, 2, 2] = [45, 120 * median, 90 * .7]
                history[2, 2, :2] = [390, 451]
                result = fit_predict(key, 3, history, self.pairs)
                np.testing.assert_allclose(result[:, 2], median * self.pairs[:, 1, 2])
                for target in (4, 5):
                    late = fit_predict(key, target, history, self.pairs)
                    np.testing.assert_allclose(late[:, 2], .5 * self.pairs[:, 1, 2])

    def test_training_order_including_tied_neighbors(self):
        expected = fit_predict("SP", 4, self.history, self.pairs)
        for order in ([2, 1, 0], [1, 0, 2]):
            actual = fit_predict("SP", 4, self.history[order], self.pairs)
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)

    def test_reversing_training_pulls_changes_the_predicted_direction(self):
        history = np.array([[[500, y, 180], [550, y, 100], [590, y, 50]]
                            for y in (400, 420, 440)])
        pairs = [[[500, 410, 180], [550, 410, 100]]]
        east = fit_predict("SP", 4, history, pairs)
        history[:, 2, 0] = 510
        west = fit_predict("SP", 4, history, pairs)
        self.assertGreater(east[0, 0], 550)
        self.assertLess(west[0, 0], 550)

    def test_deterministic_independent_queries_and_immutable_inputs(self):
        history, pairs = self.history.copy(), self.pairs.copy()
        batch = fit_predict("WE", 5, history, pairs)
        np.testing.assert_array_equal(batch, fit_predict("WE", 5, history, pairs))
        for i in range(len(pairs)):
            single = fit_predict("WE", 5, history, pairs[i:i+1])
            self.assertEqual(single.shape, (1, 3))
            np.testing.assert_allclose(single[0], batch[i], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(history, self.history)
        np.testing.assert_array_equal(pairs, self.pairs)

    def test_reject_unknown_map_round_or_wrong_shape(self):
        for key, target in (("unknown", 3), ("SP", 2), ("WE", 6)):
            with self.assertRaises(ValueError):
                fit_predict(key, target, self.history, self.pairs)
        for history in (self.history[0], self.history[:1], self.history[:, :2]):
            with self.assertRaises(ValueError):
                fit_predict("SP", 4, history, self.pairs)
        for pairs in (self.pairs[0], self.pairs[:0], self.history, self.pairs[:, :, :2]):
            with self.assertRaises(ValueError):
                fit_predict("SP", 4, self.history, pairs)

    def test_reject_nonfinite_and_nonshrinking_observations(self):
        for training in (True, False):
            for ring, axis, value in ((0, 0, np.nan), (-1, 1, np.inf), (-1, 2, 0),
                                      (1, 2, 180), (-1, 2, 190)):
                with self.subTest(training=training, ring=ring, axis=axis, value=value):
                    history, pairs = self.history.copy(), self.pairs.copy()
                    data = history if training else pairs
                    data[0, ring, axis] = value
                    with self.assertRaises(ValueError):
                        fit_predict("SP", 3, history, pairs)
