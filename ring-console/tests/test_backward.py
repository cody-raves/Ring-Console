"""Data-free tests for the offline end-zone experiment."""
import json
from math import dist
import unittest

import numpy as np

from ring_console import backward


class BackwardTests(unittest.TestCase):
    def setUp(self):
        self.ground = np.ones((141, 141), dtype=bool)
        self.clear = np.zeros_like(self.ground)
        self.parent = (70., 70., 50.)
        self.base = [94., 70., 20.]

    def test_neutral_empty_and_stationary(self):
        for t in (3, 4, 5):
            for valid in (self.ground, self.clear):
                fields = backward.build_fields(valid, self.clear, t, 20)
                call, direct, info = backward.predict(self.parent, self.base, fields)
                self.assertEqual(call, self.base)
                self.assertEqual(direct, self.base)
                self.assertEqual(info["move_px"], 0.)
                self.assertEqual(info["steps_to_r5"], 5-t)
                json.dumps([call, direct, info], allow_nan=False)
        fields = backward.build_fields(self.ground, self.clear, 4, 20)
        self.assertEqual(backward.predict(self.parent, [70., 70., 20.], fields)[0],
                         [70., 70., 20.])

    def test_obstruction_and_containment(self):
        blocked = self.clear.copy()
        blocked[67:74, 91:98] = True
        fields = backward.build_fields(self.ground, blocked, 3, 20)
        call, direct, info = backward.predict(self.parent, self.base, fields)
        self.assertGreater(info["after"], info["before"])
        self.assertNotEqual(call, self.base)
        for c in (call, direct):
            self.assertEqual(c[2], self.base[2])
            self.assertLessEqual(dist(c[:2], self.parent[:2])+c[2], self.parent[2]+1e-8)
        self.assertEqual(self.base, [94., 70., 20.])

    def test_propagates_only_reachable_ground(self):
        valid = self.clear.copy()
        valid[70, 70] = True
        fields = backward.build_fields(valid, self.clear, 3, 20)
        self.assertGreater(fields.backward[70, 70], fields.backward[70, 100])
        self.assertAlmostEqual(float(fields.backward[70, 100]), .1, places=5)
        self.assertFalse(np.allclose(fields.direct, fields.backward))

    def test_reject_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            backward.build_fields(self.ground, self.clear, 6, 20)
        with self.assertRaises(ValueError):
            backward.build_fields(self.ground, self.clear[:-1], 4, 20)
        fields = backward.build_fields(self.ground, self.clear, 5, 20)
        for baseline in ([94., 70., 25.], [121., 70., 20.], [float("nan"), 70., 20.]):
            with self.assertRaises(ValueError):
                backward.predict(self.parent, baseline, fields)


    def test_anchored_needs_two_compatible_endings(self):
        layers = backward.build_fields(self.ground, self.clear, 4, 20)
        def run(points):
            return backward.anchored(self.parent, self.base, layers, points)
        for bank in ([], [(94, 87)], [(94, 87), (130, 70)], [(94, 67), (94, 73)]):
            self.assertEqual(run(bank)[0], self.base)
        picked, info = run([(94, 87), (94, 86)])
        self.assertEqual(info["nearby"], 2)
        self.assertGreater(picked[1], 70.)
        self.assertLessEqual(info["move_px"], 2. + 1e-8)
        self.assertLessEqual(dist(self.parent[:2], picked[:2])+picked[2], self.parent[2]+1e-8)
        self.assertEqual(picked[2], self.base[2])
        json.dumps(info, allow_nan=False)

    def test_anchored_does_not_invent_support(self):
        layers = backward.build_fields(self.clear, self.clear, 5, 20)
        call, info = backward.anchored(self.parent, self.base, layers, [(94, 75), (95, 74)])
        self.assertEqual(call, self.base)
        self.assertEqual(info["move_px"], 0.)
