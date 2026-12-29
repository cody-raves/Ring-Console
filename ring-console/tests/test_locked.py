"""The Pages option must use the locked route, including Storm Point R5."""
import unittest
from unittest.mock import patch

from ring_console import locked, locked_heat, locked_inputs, locked_pair, locked_paths, vision


class LockedRouteTests(unittest.TestCase):
    def test_route_and_panel_scaling(self):
        for map_id, key in locked.MAPS.items():
            for stage in (2, 3, 4):
                with self.subTest(key=key, stage=stage):
                    pair = [vision.RingCircle(stage-1, 300., 300., 65.),
                            vision.RingCircle(stage, 305., 300., 30.)]
                    spot = locked_inputs.meters(key, [620., 604.])
                    native = {"spots": [[*spot, .1]]}
                    with patch.object(locked_heat, "predict", return_value=native) as heat, \
                            patch.object(locked_pair, "predict", return_value=[620., 604., 30.]) as sp, \
                            patch.object(locked_paths, "predict", return_value=[620., 604., 30.]) as bridge:
                        ring, model = locked.predict(pair, map_id, 677.5)
                    self.assertEqual(model, "Hybrid2" if key == "SP" else "Faxer V2" if stage == 4 else "Upgraded")
                    self.assertEqual(sp.called, key == "SP")
                    self.assertEqual(heat.called, key != "SP")
                    self.assertEqual(bridge.called, key != "SP" and stage != 4)
                    self.assertEqual(ring.number, stage+1)
                    self.assertAlmostEqual(ring.x, 310.)
                    self.assertAlmostEqual(ring.y, 302.)
                    self.assertAlmostEqual(ring.radius, 15.)

    def test_no_silent_substitution(self):
        pair = [vision.RingCircle(3, 620., 640., 120.), vision.RingCircle(4, 640., 620., 60.)]
        with patch.object(locked_heat, "predict", return_value={"spots": []}):
            for bad in ("edistrict", "none", "mp_rr_olympus_mu3"):
                with self.assertRaises(ValueError):
                    locked.predict(pair, bad, 1355)
        with self.assertRaises(ValueError):
            locked.predict(pair[::-1], "mp_rr_tropic_island_mu2", 1355)

    def test_reject_data_drift_before_parsing(self):
        with patch.object(locked_inputs.Path, "read_bytes", return_value=b"[]"):
            with self.assertRaisesRegex(ValueError, "verification"):
                locked_inputs._verified("maps.json")
