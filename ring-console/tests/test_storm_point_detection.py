"""Simulate crowded Hough votes; validate the actual synthetic rim pixels."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ring_console import vision


SP = "mp_rr_tropic_island_mu2"
WE = "mp_rr_desertlands_hu"
PARENT = np.array([[[315, 335, 205]]], np.float32)
REVEAL = np.array([[[315, 260, 96]]], np.float32)


def panel(reveal=True):
    image = np.full((650, 650, 3), (27, 55, 122), np.uint8)
    cv2.circle(image, (315, 335), 208, (10, 20, 54), -1)
    cv2.circle(image, (315, 335), 205, (36, 49, 51), -1)
    if reveal:
        cv2.circle(image, (315, 260), 96, (100, 103, 106), -1)
        cv2.circle(image, (315, 260), 93, (80, 86, 90), -1)
    return image


class StormPointDetectionTests(unittest.TestCase):
    def test_sp_retries_only_the_pale_reveal_on_a_miss(self):
        png = cv2.imencode(".png", panel())[1].tobytes()
        with patch.object(vision, "save_debug_image"), patch.object(
                cv2, "HoughCircles", side_effect=[PARENT, None, REVEAL]) as votes:
            result = vision.analyze_image_bytes(png, map_id=SP, stage="detect")
        self.assertTrue(result["ok"])
        self.assertEqual([r["number"] for r in result["rings"]], [1, 2])
        self.assertAlmostEqual(result["rings"][1]["radius"], 96, delta=2)
        broad, retry = [c.kwargs for c in votes.call_args_list[1:]]
        self.assertGreater(retry["minRadius"], broad["minRadius"])
        self.assertLess(retry["maxRadius"], broad["maxRadius"])

    def test_no_retry_on_success_or_a_different_map(self):
        for map_id, child, count in ((SP, REVEAL, 2), (WE, None, 0), (None, None, 0)):
            with self.subTest(map_id=map_id), patch.object(cv2, "HoughCircles", side_effect=[PARENT, child]):
                self.assertEqual(len(vision.detect_split_hough_pair(panel(), map_id)), count)

    def test_retry_must_have_a_real_reveal_and_both_validated_rims(self):
        with patch.object(cv2, "HoughCircles", side_effect=[PARENT, None, REVEAL]):
            self.assertEqual(vision.detect_split_hough_pair(panel(False), SP), [])
        with patch.object(cv2, "HoughCircles", side_effect=[PARENT, None, REVEAL]), patch.object(
                vision, "fit_rim", return_value=None):
            self.assertEqual(vision.detect_split_hough_pair(panel(), SP), [])
