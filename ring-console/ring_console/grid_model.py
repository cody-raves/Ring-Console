"""Opt-in regional next-ring model; inference needs only the compact grid."""
import base64
from functools import lru_cache
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from . import vision

METHOD = "field_grid_v1"
SIDE = 1355
SIZE = 64
MAPS = {"mp_rr_desertlands_hu": "WE", "mp_rr_tropic_island_mu2": "SP"}
MODEL_PATH = Path(__file__).with_name("data") / (METHOD + ".json")


def interpolate(grid, positions):
    """Bilinear lookup at (x, y) reference positions, with grid indexed [y, x].

    Corners store signed components scaled by 127. Interpolate travel separately
    so two differing directions don't automatically shorten a strong pull.
    If the direction cancels entirely, stay centered.
    """
    grid = np.asarray(grid)
    if (grid.shape != (SIZE, SIZE, 2) or grid.dtype != np.int8
            or np.any(grid == -128)):
        raise ValueError("Expected a 64×64×2 int8 grid scaled by 127")
    positions = np.asarray(positions, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 2 or not np.isfinite(positions).all()
            or np.any(positions < 0) or np.any(positions > SIDE)):
        raise ValueError("Expected finite (x, y) positions on the reference panel")

    # Samples lie at cell centers, not on grid lines. Extend the outermost
    # samples through the half-cell margin at each edge.
    coords = np.clip(positions * SIZE / SIDE - .5, 0., SIZE - 1.)
    left, top = np.floor(coords).astype(int).T
    right, bottom = np.minimum(left + 1, SIZE - 1), np.minimum(top + 1, SIZE - 1)
    dx, dy = coords.T - [left, top]
    weights = np.stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy), axis=1)
    corners = np.stack([grid[top, left], grid[top, right],
                        grid[bottom, left], grid[bottom, right]], axis=1) / 127.
    direction = (corners * weights[..., None]).sum(axis=1)
    travel = (np.linalg.norm(corners, axis=2) * weights).sum(axis=1, keepdims=True)
    magnitude = np.linalg.norm(direction, axis=1, keepdims=True)
    heading = np.divide(direction, magnitude, out=np.zeros_like(direction), where=magnitude >= 1e-8)
    return heading * np.minimum(1., travel)


@lru_cache(maxsize=6, typed=True)
def load(map_id, target):
    """Decode the requested model only. Cached grids are read-only."""
    if map_id not in MAPS or not isinstance(target, Integral) or target not in (3, 4, 5):
        raise ValueError("Expected a supported map and target R3–R5")
    try:
        data = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        if type(data["version"]) is not int or data["version"] != 1 or data["size"] != SIZE:
            raise ValueError("Unsupported grid format")
        model = data["models"][MAPS[map_id]][str(target)]
        ratio = model["ratio"]
        if type(ratio) not in (float, int) or not 0 < ratio < 1:
            raise ValueError("Expected a shrinking radius ratio")
        raw = base64.b64decode(model["vectors"], validate=True)
        grid = np.frombuffer(raw, dtype=np.int8).reshape(SIZE, SIZE, 2)
        if np.any(grid == -128):
            raise ValueError("Invalid displacement component")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"Unavailable or invalid grid for {MAPS[map_id]} R{target}") from exc
    return grid, ratio


def predict(pair, map_id, side=SIDE):
    """Return one R3–R5 prediction, in the same crop coordinates as the pair."""
    if (not isinstance(side, Real) or isinstance(side, bool) or not isfinite(side) or side <= 0
            or not isinstance(pair, (tuple, list)) or len(pair) != 2
            or any(not isinstance(c, vision.RingCircle) or not isinstance(c.number, Integral)
                   or not all(isinstance(v, Real) and isfinite(v) for v in (c.x, c.y, c.radius))
                   or not (0 <= c.x < side and 0 <= c.y < side) for c in pair)
            or pair[0].number not in (1, 2, 3) or pair[1].number != pair[0].number + 1
            or not pair[0].radius > pair[1].radius > 0):
        raise ValueError("Expected a positive crop side and consecutive shrinking rings R1–R4")
    parent = pair[1]
    target = int(parent.number) + 1
    grid, ratio = load(map_id, target)
    center = np.array([parent.x, parent.y], dtype=float)
    step = interpolate(grid, [center / side * SIDE])[0]
    radius = float(parent.radius) * ratio
    x, y = center + (float(parent.radius) - radius) * step
    return vision.RingCircle(target, float(x), float(y), radius, source="prediction:field-grid-v1")
