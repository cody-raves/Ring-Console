"""Pool two same-map estimators using only earlier, disjoint histories.

The caller provides Public and supplemental paths on the 1355 px panel.
Inputs are (games, 5, 3) measured circles, with coordinates (x, y, radius).
The displacement grids can be blended offline; no records are shipped.
"""
from numbers import Integral

import numpy as np


def _paths(bank, target):
    paths = np.asarray(bank, dtype=float)
    if not isinstance(target, Integral) or target not in (3, 4, 5):
        raise ValueError("Expected a target of R3–R5")
    if paths.ndim != 3 or paths.shape[1:] != (5, 3) or not len(paths):
        raise ValueError("Expected a nonempty bank of R1–R5 paths")
    return paths


def weight(public, extra, target, points):
    """Expanded-model share (N×1) from distances to the nearest parent centers."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite parent centers (N×2)")

    def nearest(bank):
        centers = _paths(bank, target)[:, target-2, :2]
        if not np.isfinite(centers).all():
            raise ValueError("Nonfinite historical parent center")
        return np.linalg.norm(points[:, None] - centers, axis=2).min(axis=1, keepdims=True)

    delta = nearest(extra) - nearest(public)
    return (2./3.) / (1. + np.exp(np.clip(delta / 15., -15., 15.)))


def blend(public, extra, target, points, base, expanded):
    """Interpolate every output column, including radius for circle predictions."""
    w = weight(public, extra, target, points)
    a, b = np.asarray(base, dtype=float), np.asarray(expanded, dtype=float)
    if (a.ndim != 2 or a.shape != b.shape or len(a) != len(w)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected matched finite model outputs for each parent")
    return a + w * (b - a)
