"""Synthetic compact-grid tests; no fitted model or replay data required."""
import base64
import json
import unittest
from unittest.mock import patch

import numpy as np

from ring_console import grid_model as model
from ring_console.vision import RingCircle


WE = "mp_rr_desertlands_hu"
SP = "mp_rr_tropic_island_mu2"
CELL = 1355 / 64


class GridModelTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((64, 64, 2), dtype=np.int8)
        model.load.cache_clear()
        self.addCleanup(model.load.cache_clear)

    def test_xy_order_cell_centers_and_margins(self):
        self.grid[0, 0] = [127, 0]
        self.grid[9, 3] = [-64, 32]
        self.grid[-1, -1] = [0, -127]
        xy = [[0, 0], [3.5*CELL, 9.5*CELL], [1355, 1355], [9.5*CELL, 3.5*CELL]]
        expected = [[1, 0], [-64/127, 32/127], [0, -1], [0, 0]]
        np.testing.assert_allclose(model.interpolate(self.grid, xy), expected)
        self.assertEqual(model.interpolate(self.grid, np.empty((0, 2))).shape, (0, 2))

    def test_blend_length_separately_and_handle_opposite_headings(self):
        self.grid[:2, :2] = [[[127, 0], [0, 127]], [[0, -127], [-127, 0]]]
        positions = CELL * np.array([[1., .5], [1., 1.], [.75, 1.]])
        before = self.grid.copy()
        values = model.interpolate(self.grid, positions)
        unit = 1 / np.sqrt(2)
        np.testing.assert_allclose(values, [[unit, unit], [0, 0], [unit, -unit]], atol=1e-12)
        np.testing.assert_array_equal(self.grid, before)
        self.grid[:] = [90, 90]  # Rounding a full diagonal gives a norm just over one.
        np.testing.assert_allclose(model.interpolate(self.grid, [[0, 0]]), [[unit, unit]])
        self.grid[0, 0] = [0, 0]
        self.grid[0, 1] = [127, 0]
        np.testing.assert_allclose(model.interpolate(self.grid, [[CELL, 0]]), [[.5, 0]])

    def test_predict_one_step_and_crop_scaling(self):
        self.grid[9, 3] = [0, 127]
        for map_id in (WE, SP):
            for target in (3, 4, 5):
                for scale in (1., .4):
                    x, y = 3.5*CELL*scale, 9.5*CELL*scale
                    pair = [RingCircle(target-2, x, y-20*scale, 90*scale),
                            RingCircle(target-1, x, y, 50*scale)]
                    with patch.object(model, "load", return_value=(self.grid, .6)) as load:
                        call = model.predict(pair, map_id, 1355*scale)
                    load.assert_called_once_with(map_id, target)
                    self.assertIsInstance(call, RingCircle)
                    self.assertEqual(call.number, target)
                    np.testing.assert_allclose([call.x, call.y, call.radius],
                                               [x, y+20*scale, 30*scale])

    def test_load_validates_format_and_signed_byte_order(self):
        self.grid[9, 3] = [1, -127]
        encoded = base64.b64encode(self.grid.tobytes()).decode("ascii")
        entry = dict(ratio=.6, vectors=encoded)
        payload = dict(version=1, size=64, models={"SP": {"3": entry}})
        invalid = [dict(payload, version=2), dict(payload, size=32), dict(payload, models={})]
        for change in (dict(ratio=0), dict(ratio=1), dict(ratio=float("nan")),
                       dict(vectors=encoded+"!"), dict(vectors="AA==")):
            invalid.append(dict(payload, models={"SP": {"3": dict(entry, **change)}}))
        with patch.object(model, "MODEL_PATH") as path:
            for malformed in invalid:
                path.read_text.return_value = json.dumps(malformed)
                with self.assertRaises(ValueError):
                    model.load(SP, 3)
            path.read_text.return_value = json.dumps(payload)
            grid, ratio = model.load(SP, 3)
            self.assertEqual(ratio, .6)
            self.assertFalse(grid.flags.writeable)
            np.testing.assert_array_equal(grid, self.grid)
            with self.assertRaises(ValueError):
                model.load(WE, 3)

    def test_reject_malformed_inputs(self):
        for positions in ([1., 2.], [[1., 2., 3.]], [[np.nan, 2.]], [[1356, 0]]):
            with self.assertRaises(ValueError):
                model.interpolate(self.grid, positions)
        for bad in (self.grid[0], self.grid.astype(float), np.full_like(self.grid, -128)):
            with self.assertRaises(ValueError):
                model.interpolate(bad, [[0, 0]])
        for key, target in [("unknown", 3), (SP, 6), (WE, 2)]:
            with self.assertRaises(ValueError):
                model.load(key, target)
        a, b = RingCircle(1, 100, 100, 80), RingCircle(2, 100, 100, 40)
        for pair in ([a], [b, a], [a, RingCircle(3, 100, 100, 40)],
                     [a, RingCircle(2, 100, 100, 80)], [a, RingCircle(2, 100, np.nan, 40)]):
            with self.assertRaises(ValueError):
                model.predict(pair, WE)
        for side in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                model.predict([a, b], SP, side)
