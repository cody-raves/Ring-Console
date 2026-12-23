"""Exercise the local opt-in grid from synthetic detections through HTTP."""
import io
import unittest
from importlib.util import find_spec
from math import hypot
from unittest.mock import patch

import cv2
import numpy as np

from ring_console import grid_model, vision


WE = "mp_rr_desertlands_hu"
SP = "mp_rr_tropic_island_mu2"


def pair(first):
    outer, inner = (156, 78, 48, 24)[first - 1:first + 1]
    return [vision.RingCircle(first, 250, 260, outer),
            vision.RingCircle(first + 1, 270, 260, inner)]


class GridApiTests(unittest.TestCase):
    def setUp(self):
        self.png = cv2.imencode(".png", np.zeros((542, 542, 3), np.uint8))[1].tobytes()
        for stub in (patch.object(vision, "save_debug_image"),
                     patch.object(vision, "detect_split_hough_pair", return_value=pair(1)),
                     patch.object(vision, "detect_later_pair", side_effect=lambda crop, first: pair(first))):
            stub.start()
            self.addCleanup(stub.stop)

    def assert_grid_result(self, result, first):
        self.assertTrue(result["ok"])
        self.assertEqual(result["model"], grid_model.METHOD)
        self.assertEqual(result["candidates"], [])
        self.assertEqual([r["number"] for r in result["rings"]], [first, first + 1])
        self.assertEqual([r["number"] for r in result["predictions"]], [first + 2])
        parent = result["rings"][-1]
        child = result["predictions"][0]
        self.assertTrue(0 < child["radius"] < parent["radius"])
        step = hypot(child["cropX"] - parent["cropX"], child["cropY"] - parent["cropY"])
        self.assertLessEqual(step + child["radius"], parent["radius"] + .02)

    def test_packaged_grids_use_only_the_requested_map_and_round(self):
        for map_id in (WE, SP):
            for first in (1, 2, 3):
                with self.subTest(map_id=map_id, first=first), patch.object(
                        grid_model, "load", wraps=grid_model.load) as load:
                    result = vision.analyze_image_bytes(
                        self.png, first_ring=first, map_id=map_id, field_grid=True)
                    load.assert_called_once_with(map_id, first + 2)
                    self.assert_grid_result(result, first)

    def test_non_prediction_stages_and_classic_skip_the_grid(self):
        with patch.object(grid_model, "predict") as predict:
            for stage in ("crop", "detect"):
                result = vision.analyze_image_bytes(self.png, stage=stage, map_id=WE, field_grid=True)
                self.assertEqual(result["predictions"], [])
            classic = vision.analyze_image_bytes(self.png, map_id=SP)
            self.assertEqual([r["number"] for r in classic["predictions"]], [3, 4, 5])
            predict.assert_not_called()

    def test_rejects_invalid_map_and_mixed_models(self):
        for options in (dict(map_id="none"), dict(map_id=WE, we_tuned=True),
                        dict(map_id=SP, trial_ranking=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                vision.analyze_image_bytes(self.png, field_grid=True, **options)

    @unittest.skipUnless(find_spec("flask"), "Flask required for HTTP adapter")
    def test_flask_routes_opt_in_only_and_rejects_invalid_combinations(self):
        from app import app

        client = app.test_client()

        def post(**options):
            data = dict(image=(io.BytesIO(self.png), "synthetic.png"), mapId=WE)
            return client.post("/api/analyze", data={**data, **options})

        for map_id in (WE, SP):
            for first in (1, 2, 3):
                with self.subTest(map_id=map_id, first=first):
                    response = post(mapId=map_id, fieldGrid="true", firstRing=str(first))
                    self.assertEqual(response.status_code, 200)
                    self.assert_grid_result(response.get_json(), first)
        for options in ({}, dict(fieldGrid="false")):
            response = post(**options)
            self.assertEqual(response.status_code, 200)
            self.assertEqual([r["number"] for r in response.get_json()["predictions"]], [3, 4, 5])
        for options in (dict(mapId="mp_rr_olympus_mu3"), dict(weTuned="true"), dict(trialRanking="true")):
            response = post(fieldGrid="true", **options)
            self.assertEqual(response.status_code, 400)
            self.assertFalse(response.get_json()["ok"])
