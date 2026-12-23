"""Synthetic checks for the offline destination experiment."""
import unittest

import numpy as np

if __package__:
    from .destination_probe import predict
else:
    from destination_probe import predict


class DestinationProbeTest(unittest.TestCase):
    def setUp(self):
        self.history = np.array([
            [[495, 500, 60], [500, 500, 40], [x, y, 20]]
            for x, y in [(510, 500), (500, 510), (512, 502)]
        ], dtype=float)
        # The three parents have three, one and zero reachable destinations.
        self.pairs = np.array([
            [[x - 5, 500, 60], [x, 500, 40]] for x in (500, 531, 550)
        ], dtype=float)
        self.calls = self.pairs[:, 1] + [10, 0, -20]

    def test_unsupported_calls_fall_back_exactly(self):
        actual = predict(self.history, self.pairs[1:], self.calls[1:])
        np.testing.assert_array_equal(actual, self.calls[1:])

    def test_rotation_preserves_travel_radius_and_inputs(self):
        inputs = self.history, self.pairs, self.calls
        originals = [a.copy() for a in inputs]
        actual = predict(*inputs)
        for after, before in zip(inputs, originals):
            np.testing.assert_array_equal(after, before)
        self.assertFalse(np.shares_memory(actual, self.calls))
        self.assertGreater(actual[0, 1], self.calls[0, 1])
        np.testing.assert_array_equal(actual[:, 2], self.calls[:, 2])
        travel = np.linalg.norm(actual[:, :2] - self.pairs[:, 1, :2], axis=1)
        np.testing.assert_allclose(travel, 10, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(actual[1:], self.calls[1:])

    def test_batch_matches_individual_predictions(self):
        # Exactly two reachable destinations, including one on the boundary.
        self.pairs[1, :, 0] -= 1
        self.calls[1, 0] -= 1
        batch = predict(self.history, self.pairs, self.calls)
        self.assertGreater(batch[1, 1], self.calls[1, 1])
        for row, pair, call in zip(batch, self.pairs, self.calls):
            single = predict(self.history, pair[None], call[None])
            np.testing.assert_allclose(row, single[0], rtol=0, atol=1e-10)

    def test_small_unsupported_parent_does_not_break_batch(self):
        # An unsupported parent smaller than historical R3 must not enter design.
        self.pairs[2, 1, 2] = 19
        self.calls[2, 2] = 9
        individual = np.concatenate([
            predict(self.history, pair[None], call[None])
            for pair, call in zip(self.pairs, self.calls)
        ])
        batch = predict(self.history, self.pairs, self.calls)
        np.testing.assert_allclose(batch, individual, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
