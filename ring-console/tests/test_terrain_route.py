import unittest
import numpy as np

from ring_console import terrain_route as route


class TerrainRouteTests(unittest.TestCase):
    def test_heading_only_and_training_separate(self):
        bank = np.array([[[600, 600, 120], [645, 640, 60], [657, 660, 30]],
                         [[670, 510, 120], [680, 560, 60], [675, 582, 30]]], float)
        maps = route.layers(np.broadcast_to(np.arange(1355, dtype=np.float32)[:, None] % 45,
                                            (1355, 1355)))
        model = route.fit(bank, maps, 2.)
        pairs = bank[:, :2].copy()
        calls = np.array([[666., 640., 30.], [680., 560., 30.]])
        saved = calls.copy()
        result = route.rotate(pairs, calls, maps, model)
        np.testing.assert_array_equal(saved, calls)
        np.testing.assert_array_equal(calls[:, 2], result[:, 2])
        np.testing.assert_array_equal(calls[1], result[1])
        self.assertGreater(abs(result[0, 1]-640), .0001)
        self.assertAlmostEqual(np.linalg.norm(result[0, :2]-pairs[0, 1, :2]), 21.)
        bank[:] = np.nan
        np.testing.assert_allclose(result, route.rotate(pairs, calls, maps, model))

    def test_reject_invalid_bank(self):
        for bad in (np.zeros((1, 2, 3)), np.ones((1, 3, 3)), np.full((1, 3, 3), np.nan)):
            with self.assertRaises(ValueError):
                route.fit(bad, [], 1.)
