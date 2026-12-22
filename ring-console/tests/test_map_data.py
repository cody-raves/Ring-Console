import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from ring_console.invalid_zones import MAP_OPTIONS, make_invalid_zone_mask
from tools import fetch_invalid_zones as als


class MapDataTest(unittest.TestCase):
    def test_base_map_alias_and_selected_build(self):
        local = "mp_rr_desertlands_hu"
        remote = "mp_rr_desertlands_mu5"
        build = {"id": "b", "date": "2026-11-18", "season": {"number": 31, "split": 1},
                 "game_version": "v3", "key": "k"}
        boot = {"map": remote, "v": "b", "builds": [{"id": "a"}, build]}
        page = f"const BOOT = {json.dumps(boot)}; unproject([0, 16384], 6); unproject([16384, 0], 6)"
        circles = [{"x": 120, "y": 240, "radius": 30}]
        data = {"map": {"id": remote}, "build": build,
                "layers": {"invalidEndZones": circles, "endLocation": circles}}
        with patch.object(als, "fetch", side_effect=[page, json.dumps(data)]):
            payload = als.fetch_map(local)
        self.assertEqual(payload["sourceBuild"]["id"], "b")
        self.assertEqual(payload["sourceMapId"], remote)
        self.assertEqual(payload["mapId"], local)
        self.assertEqual(payload["invalidEndZones"], circles)
        data["build"] = {"id": "a"}
        with patch.object(als, "fetch", side_effect=[page, json.dumps(data)]):
            with self.assertRaisesRegex(ValueError, "wrong map or build"):
                als.fetch_map(local)

    def test_reject_bad_layers(self):
        for bad in (None, [], [{}], [{"x": 1, "y": 1, "radius": 0}],
                    [{"x": float("nan"), "y": 1, "radius": 1}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                als.validate_circles(bad, 16384, "invalidEndZones")

    def test_failed_fetch_does_not_replace_existing_map(self):
        first = next(iter(als.MAPS))
        with TemporaryDirectory() as folder, patch.object(als, "DATA_DIR", Path(folder)):
            path = Path(folder) / f"{first}.json"
            path.write_text("original", encoding="utf-8")
            with patch.object(als, "fetch_map", side_effect=[{"mapId": first}, ValueError("bad data")]):
                with self.assertRaisesRegex(ValueError, "bad data"):
                    als.refresh()
            self.assertEqual(path.read_text(encoding="utf-8"), "original")

    def test_bundled_layers_and_off_mode(self):
        self.assertEqual(set(als.MAPS), set(MAP_OPTIONS))
        for map_id in MAP_OPTIONS:
            with self.subTest(map_id=map_id):
                mask, info = make_invalid_zone_mask((512, 512), map_id)
                self.assertEqual(info["mapId"], map_id)
                self.assertTrue(info["sourceBuild"]["date"])
                self.assertGreater(info["invalidZoneCount"], 0)
                self.assertTrue(mask.any() and not mask.all())
        mask, info = make_invalid_zone_mask((512, 512), "none")
        self.assertFalse(info["enabled"])
        self.assertTrue(mask.all())
