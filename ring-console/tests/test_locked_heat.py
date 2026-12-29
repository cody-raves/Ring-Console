"""Synthetic odds fixtures; no download, production records or native engine needed."""
import unittest
from unittest.mock import patch

import numpy as np

from ring_console import locked_heat as model


class LockedHeatTests(unittest.TestCase):
    def setUp(self):
        config = dict(
            ringRadiiMeters=[680, 330, 200, 100, 50],
            pullCenter=dict(x=1000, y=1200),
            pull=dict(innerMeters=762, outerMeters=1050, angleDegrees=30),
            pois=[
                dict(name='a', outline=[[385, 1030], [460, 1030], [460, 1190], [385, 1190]]),
                dict(name='b', outline=[[450, 1170], [490, 1170], [490, 1220], [450, 1220]]),
            ],
        )
        # Includes an overlap (smaller POI wins) and two points outside both.
        games = np.array([[413, 1100, 112, -75, 30, 22], [451, 1173, -94, 110, 10, -31],
                          [467, 1202, -52, -94, 22, -13], [370, 1144, 94, 10, 33, 31],
                          [520, 1296, -80, -45, -33, -33]], float)
        stats = [dict(ring=stage, poi=name, probability=pr)
                 for stage in (2, 3, 4) for name, pr in [('a', .23), ('b', .77)]]
        for cache in (model._history, model._likelihood):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        data = patch.object(model, 'inputs', return_value=(config, games, stats))
        data.start()
        self.addCleanup(data.stop)

    def test_native_parity(self):
        # Numeric outputs for the synthetic map from the pinned V2 reference.
        for stage, side, pitch, center, spot in [
            (2, 79, 8., .0010009354, [399., 1161., .5326976747892331]),
            (3, 85, 4., .00020654689, [463., 1205., .3310221855354030]),
            (4, 85, 1.5, .00017743053, [437., 1168.5, .2367411937593715]),
        ]:
            with self.subTest(stage=stage):
                result = model.predict('ED', stage, [431., 1137.])
                heat = result['heat']
                self.assertEqual((result['n'], result['cell']), (side, pitch))
                self.assertEqual(heat.shape, (side, side))
                self.assertEqual(heat.dtype, np.float32)
                self.assertTrue(np.all(heat >= 0))
                self.assertAlmostEqual(heat.sum(dtype=float), 1., places=6)
                self.assertAlmostEqual(heat[side//2, side//2], center, places=9)
                np.testing.assert_allclose(result['spots'], [spot], rtol=1e-6)

    def test_no_support_or_bad_input(self):
        result = model.predict('WE', 4, [2000., 2000.])
        self.assertIsNone(result['heat'])
        self.assertEqual(result['spots'], [])
        for args in [('SP', 3, [10., 15.]), ('WE', 5, [10., 15.]), ('ED', 2, [np.nan, 0])]:
            with self.assertRaises(ValueError):
                model.predict(*args)
