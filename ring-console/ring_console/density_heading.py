"""Offline World's Edge R3 density adjustment on the 1355 px reference panel."""
import numpy as np

from .direction_field import bound, norm


def correct(pairs, predictions, history):
    """Adjust R3 estimates toward higher historical R3 relative to R2 density.

    Inputs are (x, y, radius) triples: N measured R1/R2 pairs, N baseline
    R3 estimates and M earlier same-map R1–R3 paths. The caller must exclude
    the query and any future paths. No history is loaded or retained here.
    """
    pairs = np.asarray(pairs, dtype=float)
    calls = np.array(predictions, dtype=float, copy=True)
    bank = np.asarray(history, dtype=float)
    for rows, count in ((pairs, 2), (bank, 3)):
        if (rows.ndim != 3 or rows.shape[1:] != (count, 3) or not len(rows)
                or not np.isfinite(rows).all() or np.any(rows[:, -1, 2] <= 0)
                or np.any(np.diff(rows[:, :, 2], axis=1) >= 0)
                or np.any(rows[:, 1:, :2] < 0) or np.any(rows[:, 1:, :2] >= 1355)):
            raise ValueError(f"Expected nonempty finite, shrinking R1–R{count} paths on the reference panel")
    if calls.shape != (len(pairs), 3) or not np.isfinite(calls).all() or np.any(calls[:, 2] <= 0):
        raise ValueError("Expected one finite positive-radius R3 estimate per pair")

    parent = pairs[:, 1, :2]
    step = calls[:, :2] - parent
    room = pairs[:, 1, 2:] - calls[:, 2:]
    if np.any(room <= 0) or np.any(norm(step) > room + 1e-6):
        raise ValueError("R3 estimate must be contained in the measured R2")

    midpoint = (parent + calls[:, :2]) / 2

    def gradient(centers):
        offsets = (centers[None] - midpoint[:, None]) / 120.
        weights = np.exp(-.5 * np.sum(offsets**2, axis=2))
        # A small background mass damps the slope where both rings are rare.
        return (weights[..., None] * offsets).sum(1) / (.15 + weights.sum(1, keepdims=True))

    tilt = gradient(bank[:, 2, :2]) - gradient(bank[:, 1, :2])
    calls[:, :2] = parent + room * bound(step / room + .25 * tilt)
    return calls
