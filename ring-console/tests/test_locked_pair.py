"""Synthetic examples scored by the frozen offline Hybrid2 implementation."""
import unittest

import numpy as np

from ring_console.locked_pair import predict
from ring_console.vision import RingCircle


class LockedPairTests(unittest.TestCase):
    def test_replay_parity(self):
        cases = [
            ("SP", 2, (650, 710, 410), (580, 515, 198), (650.17309453, 467.62834863, 105.4)),
            ("SP", 3, (588, 680, 198), (632, 761, 105.4), (642.99254694, 801.52432801, 52.7)),
            ("SP", 4, (600, 364, 105.4), (631, 386, 52.7), (621.91886764, 389.50422645, 26.35)),
            # No occupied ending and no nearby starting point: Pair v1 fallback.
            ("SP", 4, (550, 510, 105.4), (532, 472, 52.7), (533.82970405, 469.57967355, 26.35)),
            ("WE", 2, (600, 650, 400), (660, 530, 195), (707.98891606, 526.75889792, 120)),
            ("WE", 3, (800, 570, 195), (810, 500, 120), (797.08704182, 467.81422304, 60)),
        ]
        for key, stage, outer, parent, expected in cases:
            with self.subTest(key=key, stage=stage, parent=parent):
                pair = [RingCircle(stage - 1, *outer), RingCircle(stage, *parent)]
                np.testing.assert_allclose(predict(key, pair), expected, atol=1e-5, rtol=0.)

    def test_reject_other_routes_and_bad_geometry(self):
        pair = [RingCircle(3, 600, 364, 105.4), RingCircle(4, 631, 386, 52.7)]
        for key, rings in (("WE", pair), ("ED", pair), ("SP", pair[::-1]),
                           ("SP", pair[:1]), ("SP", [pair[0], RingCircle(4, 631, 386, 106)])):
            with self.subTest(key=key, rings=rings), self.assertRaises(ValueError):
                predict(key, rings)
