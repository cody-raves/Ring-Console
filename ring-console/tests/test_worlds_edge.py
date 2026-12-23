"""Offline tests for the public single-screenshot predictor and aggregate UI."""
import io
import json
import unittest
from importlib.util import find_spec
from math import dist
from unittest.mock import patch

import cv2
import numpy as np

from ring_console import backtest, vision, worlds_edge as we


def pair(first=1, scale=1.):
    outer, inner = (390, 195, 120, 60)[first - 1:first + 1]
    gap = (14, 6, 0)[first - 1]
    return [vision.RingCircle(first, (700 - outer + inner + gap) * scale, 650 * scale, outer * scale),
            vision.RingCircle(first + 1, 700 * scale, 650 * scale, inner * scale)]


class WorldsEdgeTests(unittest.TestCase):
    def test_crop_scale_preserves_contact_and_rescales_all_picks(self):
        for first, contact in enumerate(("Separated", "Borderline", "Touching"), 1):
            with self.subTest(first=first):
                full, details = we.predict(pair(first))
                small, scaled = we.predict(pair(first, .4), side=542)
                self.assertEqual(full.number, first + 2)
                self.assertEqual(details["model"], "Gap V2" if first == 1 else "WE V5")
                self.assertEqual(details["contact"], contact)
                self.assertEqual(scaled["contact"], contact)
                self.assertEqual(scaled["gapPct"], details["gapPct"])
                self.assertAlmostEqual(scaled["gapPx"], details["gapPx"] * .4)
                parent = pair(first)[1]
                self.assertLessEqual(dist(parent.center, full.center) + full.radius, parent.radius + .001)
                np.testing.assert_allclose([small.x, small.y, small.radius],
                                           np.array([full.x, full.y, full.radius]) * .4)
                self.assertIn("Classic", [p["name"] for p in scaled["compared"]])
                for original, reduced in zip(details["compared"], scaled["compared"], strict=True):
                    self.assertEqual(reduced["name"], original["name"])
                    for field in ("cropX", "cropY", "radius"):
                        self.assertAlmostEqual(reduced[field], original[field] * .4, delta=.01)

    def test_rejects_invalid_pairs_and_scales(self):
        outer, inner = pair()
        for rings in ([outer], [inner, outer], [outer, vision.RingCircle(3, 700, 650, 120)],
                      [outer, vision.RingCircle(2, 700, 650, 400)],
                      [outer, vision.RingCircle(2, float("nan"), 650, 100)]):
            with self.assertRaises(ValueError):
                we.predict(rings)
        for side in (0, -1, float("inf")):
            with self.assertRaises(ValueError):
                we.predict(pair(), side)

    def test_packaged_terrain_and_obstruction_veto(self):
        mask, points, terrain = we.map_data()
        self.assertEqual(mask.shape, (we.SIZE, we.SIZE))
        self.assertEqual(terrain.shape, mask.shape)
        self.assertEqual(terrain.dtype, np.bool_)
        self.assertTrue(points and terrain.any() and not terrain.all())
        clear = np.ones((200, 200), dtype=bool)
        blocked = ~clear
        rings = [vision.RingCircle(3, 140, 100, 120), vision.RingCircle(4, 100, 100, 60)]
        base = [110, 100, 30]
        self.assertEqual(we.we_pull_pick(rings, base, "vote", clear, blocked),
                         ([80, 100, 30], "outward"))
        blocked[100, 80] = True
        self.assertEqual(we.we_pull_pick(rings, base, "vote", clear, blocked), (base, "baseline"))


class ImageApiTests(unittest.TestCase):
    def setUp(self):
        self.png = cv2.imencode(".png", np.zeros((542, 542, 3), np.uint8))[1].tobytes()
        for stub in (patch.object(vision, "save_debug_image"),
                     patch.object(vision, "detect_split_hough_pair", return_value=pair(scale=.4))):
            stub.start()
            self.addCleanup(stub.stop)

    def test_one_step_and_classic_are_distinct(self):
        tuned = vision.analyze_image_bytes(self.png, map_id=we.MAP_ID, we_tuned=True)
        self.assertTrue(tuned["ok"])
        self.assertEqual(tuned["model"], "Gap V2")
        self.assertEqual(tuned["analysis"]["gapPx"], 5.6)
        self.assertEqual([r["number"] for r in tuned["predictions"]], [3])
        self.assertEqual(tuned["candidates"], [])
        classic = vision.analyze_image_bytes(self.png, map_id=we.MAP_ID)
        self.assertEqual([r["number"] for r in classic["predictions"]], [3, 4, 5])

    def test_tuned_rejects_other_maps_and_legacy_ranking(self):
        for map_id, trial in (("mp_rr_tropic_island_mu2", False), (we.MAP_ID, True)):
            with self.subTest(map_id=map_id, trial=trial), self.assertRaises(ValueError):
                vision.analyze_image_bytes(self.png, map_id=map_id, trial_ranking=trial, we_tuned=True)

    @unittest.skipUnless(find_spec("flask"), "Flask required for HTTP adapter")
    def test_flask_tuned_form_and_incompatible_options(self):
        from app import app

        client = app.test_client()

        def post(**options):
            data = dict(image=(io.BytesIO(self.png), "synthetic.png"), weTuned="true", mapId=we.MAP_ID)
            return client.post("/api/analyze", data={**data, **options})

        self.assertEqual(post().get_json()["model"], "Gap V2")
        self.assertEqual(len(post(weTuned="false").get_json()["predictions"]), 3)
        for options in (dict(mapId="none"), dict(trialRanking="true")):
            response = post(**options)
            self.assertEqual(response.status_code, 400)
            self.assertFalse(response.get_json()["ok"])
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        block = page.get_data(as_text=True).split('id="weBacktestData"', 1)[1]
        data = json.loads(block.split(">", 1)[1].split("</div>", 1)[0])
        self.assertEqual(set(data), {"matches", "overall", "rounds"})


class BacktestTests(unittest.TestCase):
    def test_only_well_formed_aggregates_can_be_embedded(self):
        rows = [dict(round=i, n=1, before=20., after=50.) for i in (3, 4, 5)]
        summary = dict(matches=1, overall=dict(n=3, before=20., after=50.), rounds=rows)

        def render(data):
            with patch("pathlib.Path.read_text", side_effect=["<!-- we-backtest -->", json.dumps(data)]):
                return backtest.render_index("static")

        self.assertEqual(json.loads(render(summary)), summary)
        for changes in (dict(games=[]), dict(overall=dict(summary["overall"], inputs=[])),
                        dict(rounds=[dict(rows[0], name="example"), *rows[1:]]),
                        dict(rounds=rows[::-1]), dict(overall=dict(summary["overall"], n=2)),
                        dict(matches=0), dict(overall=dict(summary["overall"], after=101))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                render({**summary, **changes})
