"""Experimental reverse scoring from potential finishes. No match history or R6 labels.

All coordinates and mask pixels must be in the same reference panel. The
input prediction is an existing one-step estimate, not the next reveal.
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, radians, sin

import cv2
import numpy as np

ANCHORED = "backward_anchored_v1"


@dataclass(frozen=True)
class Fields:
    target: int
    radius: int
    direct: np.ndarray
    backward: np.ndarray


def _average(field, radius, *, rim=False):
    """Integrate over a disk or likely center displacements, with zero off-map."""
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    squared = x*x + y*y
    weights = (squared <= radius**2).astype(np.float32)
    if rim:
        # Retain interior possibilities, favor long pulls.
        weights[squared < (.7*radius)**2] *= .25
    return cv2.filter2D(field, -1, weights/weights.sum(), borderType=cv2.BORDER_CONSTANT)


def build_fields(valid, obstructed, target, radius):
    """Assign each possible next center the mass of reachable nested finishes.

    Last measured circle R5 can end anywhere within its disk. Work back
    from R5 with half-radius shrinkage and contained child displacements.
    The invalid-ending mask describes endpoints, not R3/R4/R5 centers.
    """
    if target not in (3, 4, 5) or not isfinite(radius) or radius < 1:
        raise ValueError("Expected R3–R5 and a positive pixel radius")
    if valid.ndim != 2 or valid.shape != obstructed.shape or radius > min(valid.shape):
        raise ValueError("Expected two aligned map layers")
    radius = round(radius)
    ground = valid.astype(bool) & ~obstructed.astype(bool)
    direct = _average(ground.astype(np.float32), radius)
    clearance = np.where(obstructed, .1, 1.).astype(np.float32)
    radii = [max(1, round(radius / 2**i)) for i in range(6-target)]
    finish = direct if target == 5 else _average(ground.astype(np.float32), radii[-1])
    # A little support for unmapped endings. Explicitly flag no support
    # below, rather than letting a zero layer select a direction.
    field = (.1 + .9*finish)*clearance
    for i in reversed(range(len(radii)-1)):
        field = _average(field, radii[i]-radii[i+1], rim=True)*clearance
    if not np.any(ground):
        field.fill(0)
    return Fields(target, radius, direct, field)


def predict(parent, baseline, fields):
    """Return the backward call, a direct-disk control, and supporting diagnostics.

    Keep the predicted radius. Require a material gain after penalizing
    center movement, and never extrapolate beyond the known parent circle.
    """
    px, py, outer = map(float, parent)
    x, y, radius = map(float, baseline)
    room = outer - radius
    length = hypot(x-px, y-py)
    if (not all(map(isfinite, (px, py, outer, x, y, radius)))
            or not outer > radius > 0 or round(radius) != fields.radius
            or length > room + 1e-6):
        raise ValueError("Expected a contained prediction and matching fields")
    start = [x, y, radius]
    heading = atan2(y-py, x-px)
    candidates = [start]
    if length > 1e-4:
        for offset in (0, 5, -5, 10, -10, 15, -15, 20, -20):
            theta = heading + radians(offset)
            for shift in (0, .1, -.1, .2, -.2):
                travel = length + shift*room
                if not 0 < travel <= room or (offset == shift == 0):
                    continue
                candidates.append([px+travel*cos(theta), py+travel*sin(theta), radius])

    def rank(layer):
        h, w = layer.shape
        if not 0 <= round(x) < w or not 0 <= round(y) < h:
            return start, 0., 0.
        initial = float(layer[round(y), round(x)])
        best, support, score = start, initial, initial + .04
        for point in candidates[1:]:
            cx, cy, _ = point
            if 0 <= round(cx) < w and 0 <= round(cy) < h:
                value = float(layer[round(cy), round(cx)])
                utility = value - .25*hypot(cx-x, cy-y)/radius
                if utility > score:
                    best, support, score = point, value, utility
        return list(best), initial, support

    result, initial, final = rank(fields.backward)
    control, _, _ = rank(fields.direct)
    detail = dict(target=fields.target, steps_to_r5=5-fields.target, before=initial,
                  after=final, move_px=hypot(result[0]-x, result[1]-y))
    return result, control, detail


def anchored(parent, baseline, fields, endings):
    """Project onto feasible next-center disks from other paths' measured R5s.

    Each ending is (x, y) in panel pixels. Caller must omit the complete
    query path. No observed R5 radius or subsequent step of that path is used.
    """
    px, py, outer = map(float, parent)
    x, y, radius = map(float, baseline)
    room = outer - radius
    r5 = radius / 2**(5-fields.target)
    points = np.asarray(endings, dtype=float)
    if points.shape == (0,):
        points = points.reshape(0, 2)
    if (not np.isfinite([px, py, outer, x, y, radius]).all() or not outer > radius > 0
            or round(radius) != fields.radius or hypot(x-px, y-py) > room + 1e-6
            or points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()):
        raise ValueError("Expected contained baseline and Nx2 independent R5 centers")
    # R5 must fit both the observed parent and candidate child. A straight
    # interpolation by radius supplies a nested chain whenever both hold.
    inside = np.linalg.norm(points - [px, py], axis=1) <= outer - r5
    offsets = points[inside] - [x, y]
    distances = np.linalg.norm(offsets, axis=1)
    deficit = np.maximum(0., distances - (radius-r5))
    compatible = deficit <= .5*radius
    count = int(compatible.sum())
    info = dict(target=fields.target, in_parent=int(inside.sum()), nearby=count,
                already_inside=int((deficit == 0).sum()), move_px=0.)
    original = [x, y, radius]
    if count < 2 or info["already_inside"] >= 2:
        return original, info
    # Closest point to the forecast that would still contain each R5.
    weights = np.exp(-.5*(deficit[compatible]/(.25*radius))**2)
    direction = offsets[compatible] / np.maximum(1e-9, distances[compatible, None])
    shift = weights @ (direction * deficit[compatible, None]) / (1. + weights.sum())
    shift *= min(1., .1*radius / max(1e-9, float(np.linalg.norm(shift))))
    v = np.array([x-px, y-py]) + shift
    v *= min(1., room / max(1e-9, float(np.linalg.norm(v))))
    cx, cy = (v + [px, py]).tolist()
    h, w = fields.backward.shape
    if not all(0 <= round(a) < b for a, b in ((x, w), (cx, w), (y, h), (cy, h))):
        return original, info
    before = float(fields.backward[round(y), round(x)])
    after = float(fields.backward[round(cy), round(cx)])
    if after <= 0 or after < before - .04 or hypot(cx-x, cy-y) < .5:
        return original, info
    info["move_px"] = hypot(cx-x, cy-y)
    return [cx, cy, radius], info
