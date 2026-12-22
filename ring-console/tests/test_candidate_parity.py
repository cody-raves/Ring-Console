"""Pre-refactor predictions on Sorting Factory; no screenshots or ALS revision needed."""
import unittest

import numpy as np

from ring_console.vision import RingCircle, predict_next, score_candidates


class CandidateParityTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([677.5, 677.5], dtype=np.float32)
        self.mask = np.ones((1355, 1355), dtype=bool)

    def test_complete_pool_and_six_legacy_display_choices(self):
        pair = [RingCircle(1, 754.42, 835.72, 404.83), RingCircle(2, 905.06, 967.23, 191.77)]
        pool = score_candidates(pair, self.center, self.mask)
        by_name = {item.circle.source: item.circle for item in pool}
        self.assertEqual(len(pool), 18)
        self.assertEqual(len(by_name), 18)
        np.testing.assert_allclose(by_name["center-up"].center, pair[-1].center)
        self.assertAlmostEqual(by_name["wiki-closest-edge-minus-pull"].score, 0.503299, places=5)
        np.testing.assert_allclose(by_name["thin-edge"].center, by_name["wiki-closest-edge-add"].center)

        winner, shown = predict_next(pair, self.center, self.mask)
        self.assertIs(winner, shown[0])
        self.assertEqual([ring.source for ring in shown], [
            "prediction:thin-edge", "thin-arc", "thin-side", "center-up",
            "wiki-intersect-near-minus-pull", "continue-pull",
        ])
        np.testing.assert_allclose([ring.score for ring in shown],
                                   [3.483732, 3.356239, 3.277, 0.93, 0.562499, 0.5225], atol=1e-5)
        np.testing.assert_allclose(winner.center, [929.763, 1018.042], atol=0.001)

    def test_tangent_pair_with_fixed_exclusion(self):
        pair = [RingCircle(3, 846.1, 972.4, 119.8), RingCircle(4, 857.7, 914, 59.7)]
        y, x = np.ogrid[:1355, :1355]
        self.mask[(x - 877) ** 2 + (y - 905) ** 2 <= 11 ** 2] = False
        pool = score_candidates(pair, self.center, self.mask, True)
        self.assertEqual(len(pool), 14)
        arc = next(item for item in pool if item.circle.source == "near-tangent-soft-arc")
        self.assertFalse(arc.valid_center)
        self.assertAlmostEqual(arc.circle.score, 0.426007, places=5)
        winner, shown = predict_next(pair, self.center, self.mask, True)
        self.assertEqual(len(shown), 5)
        self.assertEqual(winner.source, "prediction:wiki-intersect-near-add")
        self.assertAlmostEqual(winner.score, 2.044675, places=5)
