import unittest
from math import dist

from ring_console.gap_travel import adjust


class GapTests(unittest.TestCase):
    def test_tight_and_wide_gap(self):
        p = [100, 100, 60]
        guess = [112, 116, 30]
        for separation, we, sp in ((60, 23.5, 20), (55.5, 21.75, 17.5), (48, 20, 15)):
            pair = [[100 + separation, 100, 120], p]
            for key, expected in (("WE", we), ("SP", sp)):
                result = adjust(key, pair, guess)
                self.assertAlmostEqual(dist(p[:2], result[:2]), expected)
                self.assertAlmostEqual((result[0]-100)*4, (result[1]-100)*3)
                self.assertEqual(result[2], 30)
        self.assertEqual(guess, [112, 116, 30])

    def test_centered_and_bad_input(self):
        pair = [[160, 100, 120], [100, 100, 60]]
        for key in ("WE", "SP"):
            self.assertEqual(adjust(key, pair, [100, 100, 30]), [100, 100, 30])
            for invalid in ([131, 100, 30], [100, 100, 80], [float("nan"), 100, 30]):
                with self.assertRaises(ValueError):
                    adjust(key, pair, invalid)
