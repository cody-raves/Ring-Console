"""Exercise later rounds through the same API as the browser worker, without PNG fixtures."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ring_console import vision


def screenshot(parent, child, side=1355):
    """Synthetic storm edge, pale next zone and unrelated map markings."""
    image = np.full((1355, 1355, 3), (29, 51, 128), np.uint8)
    x, y, r = parent
    cv2.circle(image, (x, y), r + 7, (9, 18, 46), -1)
    cv2.circle(image, (x, y), r, (37, 48, 34), -1)
    # A blue circular POI is not a reveal, even if nested and the right size.
    cv2.circle(image, (x + r // 4, y), r // 2, (190, 158, 38), 4)
    if child is not None:
        u, v, radius = child
        cv2.circle(image, (u, v), radius, (105, 109, 102), -1)
        cv2.circle(image, (u, v), radius - 5, (66, 74, 65), -1)
    # Markers obscure short arcs. Their colors are brighter than either rim.
    cv2.line(image, (x - r, y + r // 2), (x + r, y), (16, 108, 242), 4)
    cv2.rectangle(image, (x - 14, y - 31), (x + 14, y - 22), (249, 248, 249), -1)
    if side != len(image):
        image = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


class LaterDetectionTests(unittest.TestCase):
    def analyze(self, png, first, stage="detect"):
        with patch.object(vision, "save_debug_image"):
            return vision.analyze_image_bytes(png, first_ring=first, stage=stage)

    def test_measures_both_circles_at_multiple_scales(self):
        pairs = [
            (2, (769, 427, 195), (769, 427, 120)),  # concentric
            (2, (350, 965, 198), (257, 965, 105)),  # tangent; not a 400/650 ratio
            (3, (581, 490, 120), (581, 550, 60)),   # tangent
            (3, (998, 714, 105), (998, 714, 52)),   # concentric
        ]
        for first, parent, child in pairs:
            for side in (678, 1355):
                with self.subTest(first=first, parent=parent, side=side):
                    result = self.analyze(screenshot(parent, child, side), first)
                    self.assertTrue(result["ok"], result.get("error"))
                    self.assertEqual(result["predictions"], [])
                    self.assertEqual([r["number"] for r in result["rings"]], [first, first + 1])
                    for ring, (x, y, radius) in zip(result["rings"], [parent, child]):
                        scale = 1355 / side
                        center = (ring["cropX"] * scale, ring["cropY"] * scale)
                        self.assertLessEqual(math.dist(center, (x, y)), 8)
                        self.assertAlmostEqual(ring["radius"] * scale, radius, delta=8)

    def test_prediction_starts_after_last_measured_circle(self):
        for first, parent, child in [
            (2, (389, 904, 195), (355, 926, 120)),
            (3, (943, 831, 119), (951, 808, 59)),
        ]:
            with self.subTest(first=first):
                png = screenshot(parent, child)
                measured = self.analyze(png, first)
                result = self.analyze(png, first, "predict")
                self.assertTrue(result["ok"], result.get("error"))
                self.assertEqual(result["rings"], measured["rings"])
                self.assertEqual([r["number"] for r in result["predictions"]],
                                 list(range(first + 2, 6)))

    def test_do_not_guess_when_visible_pair_is_invalid(self):
        for first, parent, child in [
            (2, (591, 711, 195), None),
            (3, (381, 291, 120), None),
            (3, (513, 803, 120), (701, 803, 60)),   # outside the current circle
            (2, (790, 465, 120), (790, 465, 60)),   # R3+4 supplied as R2+3
        ]:
            with self.subTest(first=first, parent=parent):
                result = self.analyze(screenshot(parent, child), first, "predict")
                self.assertFalse(result["ok"])
                for key in ("rings", "predictions", "candidates"):
                    self.assertEqual(result[key], [])
