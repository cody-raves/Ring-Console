"""Experimental World's Edge R3 heading correction on the registered 1355 px panel."""
import cv2
import numpy as np

from .direction_field import norm, unit


def correct(pairs, predictions, clearance):
    """Tilt the field bearing toward open terrain, preserving travel and radius.

    clearance is the (nonnegative) distance in pixels to the nearest marked
    mountain. Evaluate terrain at full reach even for short forecasts; use
    only a soft vote, not a hard exclusion of obstructed candidate centers.
    """
    pairs = np.asarray(pairs, dtype=float)
    calls = np.array(predictions, dtype=float, copy=True)
    distances = np.asarray(clearance, dtype=np.float32)
    if (pairs.ndim != 3 or pairs.shape[1:] != (2, 3) or not len(pairs)
            or calls.shape != (len(pairs), 3) or not np.isfinite(pairs).all()
            or not np.isfinite(calls).all() or np.any(pairs[:, 0, 2] <= pairs[:, 1, 2])
            or np.any(calls[:, 2] <= 0)):
        raise ValueError("Expected finite R1/R2 pairs and one R3 estimate per pair")
    if (distances.shape != (1355, 1355) or not np.isfinite(distances).all()
            or np.any(distances < 0)):
        raise ValueError("Expected a finite nonnegative clearance layer on a 1355 px panel")

    p = pairs[:, 1, :2]
    d = calls[:, :2] - p
    room = pairs[:, 1, 2:] - calls[:, 2:]
    if (np.any(room <= 0) or np.any(norm(d) > room + 1e-6)
            or np.any(p < 0) or np.any(p >= 1355)):
        raise ValueError("R3 estimate must be contained in the measured R2")
    angles = np.arange(72) * (np.pi / 36)
    bearings = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    field = cv2.boxFilter(np.minimum(distances / 30, 1), -1, (161, 161))
    coords = np.rint(p[:, None] + room[:, None] * bearings)
    x, y = np.clip(coords, 0, 1354).astype(int).transpose(2, 0, 1)
    scores = 8 * (unit(d) @ bearings.T + 2 * field[y, x])
    weights = np.exp(scores - scores.max(1, keepdims=True))
    mean = weights @ bearings
    heading = np.where(norm(mean) < 1e-8, unit(d), unit(mean))
    calls[:, :2] = p + norm(d) * heading
    return calls
