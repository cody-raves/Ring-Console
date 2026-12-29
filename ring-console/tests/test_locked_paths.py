"""Locked bridge parity without network access or a SciPy dependency."""
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from ring_console import locked_paths as model
from ring_console.vision import RingCircle


class LockedBridgeTests(unittest.TestCase):
    def test_draws_match_offline_sampler(self):
        # scipy.stats.qmc.Sobol(4, scramble=True, seed=5060).random_base2(17)
        uv = model._draws()
        self.assertEqual(uv.shape, (1024, 128, 4))
        digest = sha256(uv.astype("<f8").tobytes()).hexdigest()
        self.assertEqual(digest, "cff4b24409cbcc9328d8ed471fefae78b2a43969c58d2c5b9f28a18b52b21587")

    def test_utility_respects_grid_orientation_and_reach(self):
        mass = np.zeros((97, 97))
        mass[48, 96] = 1.
        np.testing.assert_array_equal(model._best(mass, 1.), [1., 0.])
        mass[48, 96] = 0.
        mass[0, 0] = 1.
        step = model._best(mass, 1.)
        self.assertLessEqual(np.linalg.norm(step), 1.)
        self.assertTrue((step < 0).all())

    def test_next_center_and_abstention_match_offline_bridge(self):
        # Synthetic map and offsets; expected disks computed independently
        # by the research implementation with the same R2 kernel.
        config = {"pullCenter": {"x": 1000., "y": 1150.},
                  "pull": {"innerMeters": 650., "outerMeters": 1050., "angleDegrees": 30.},
                  "ringRadiiMeters": [700., 330., 203., 101., 51.]}
        games = np.array([[998+2*i, 1123+3*i, 68-i, 51-i, 21-i, 10-i]
                          for i in range(60)], dtype=float)
        heat = np.array([[0, 0, 0], [1, 2, 5], [1, 1, 0]], dtype=float)
        native = {"n": 3, "cell": 20., "heat": heat / heat.sum()}
        r1, r2, r3 = (RingCircle(1, 650, 650, 410), RingCircle(2, 640, 655, 195),
                      RingCircle(3, 635, 660, 120))
        model._model.cache_clear()
        self.addCleanup(model._model.cache_clear)
        with patch.object(model, "inputs", return_value=(config, games, [])):
            for pair, expected, fallback in (
                ([r1, r2], [647.8125, 659.6875, 120.], [649.375, 656.5625, 120.]),
                ([r2, r3], [641.25, 662.5, 60.], [607.5, 636.25, 60.]),
            ):
                self.assertEqual(model.predict("ED", pair, native), expected)
                self.assertEqual(model.predict("ED", pair, {"heat": None}), fallback)
