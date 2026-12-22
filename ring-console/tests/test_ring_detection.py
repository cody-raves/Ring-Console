import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ring_console import vision


def make_map(child=True, offset=0):
    image = np.full((650, 650, 3), (27, 55, 122), np.uint8)
    cv2.circle(image, (315, 335), 208, (10, 20, 54), -1)
    cv2.circle(image, (315, 335), 205, (36, 49, 51), -1)
    # A cyan map detail resembling a second circle.
    cv2.circle(image, (310, 440), 86, (205, 175, 30), 3)
    if child:
        cv2.circle(image, (315 + offset, 226), 96, (100, 103, 106), -1)
        cv2.circle(image, (315 + offset, 226), 93, (80, 86, 90), -1)
    return image


class RingDetectionTests(unittest.TestCase):
    def test_clipped_map_requests_recapture_without_a_prediction(self):
        frame = np.full((700, 1240, 3), 170, np.uint8)
        frame[:650, 295:945] = make_map()
        frame[650:] = 0
        _, png = cv2.imencode(".png", frame[12:])
        for stage in ("crop", "detect", "predict"):
            with self.subTest(stage=stage), patch.object(vision, "save_debug_image") as save:
                result = vision.analyze_image_bytes(png.tobytes(), stage=stage)
                self.assertFalse(result["ok"])
                self.assertEqual(result["code"], "clipped-map")
                self.assertEqual(result["predictions"], [])
                save.assert_not_called()

    def test_bright_controls_and_off_center_capture(self):
        frame = np.full((700, 1240, 3), 170, np.uint8)
        frame[650:] = 0
        frame[666:682, ::4] = 255
        frame[:650, 302:952] = make_map()
        crop, info = vision.crop_map(frame)
        self.assertEqual((info.x, info.y, info.width, info.height), (302, 0, 650, 650))
        np.testing.assert_array_equal(crop, make_map())

    def test_dark_storm_edge_and_pale_inner_circle(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                image = cv2.resize(make_map(), None, fx=scale, fy=scale)
                pair = vision.detect_split_hough_pair(image)
                self.assertEqual([ring.number for ring in pair], [1, 2])
                for ring, expected in zip(pair, [(315, 335, 207), (315, 226, 96)]):
                    measured = np.array([ring.x, ring.y, ring.radius]) / scale
                    np.testing.assert_allclose(measured, expected, atol=4)

    def test_ignore_non_nested_circle(self):
        self.assertEqual(vision.detect_split_hough_pair(make_map(offset=160)), [])

    def test_missing_reveal_does_not_produce_a_prediction(self):
        _, image = cv2.imencode(".png", make_map(child=False))
        with patch.object(vision, "save_debug_image"):
            result = vision.analyze_image_bytes(image.tobytes(), stage="predict")
        self.assertFalse(result["ok"])
        self.assertEqual(result["rings"], [])
        self.assertEqual(result["predictions"], [])
