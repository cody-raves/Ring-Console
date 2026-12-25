"""Opening-only features for the frozen shortlist; requires sibling r5_geometry.py."""
import numpy as np
from r5_geometry import limits, length


def reverse_features(opening, paths, units_per_pixel, corrected=True):
    """Inputs (2,3) R1–R2, (N,3,3) candidate R3–5, each row x,y,r on 1355 grid."""
    parent = np.concatenate([np.broadcast_to(opening[1], (len(paths), 1, 3)),
                             paths[:, :-1]], axis=1)
    child = (paths[:, :, :2] - 677.5) * units_per_pixel
    delta = parent[:, :, :2] - paths[:, :, :2]
    gap = parent[:, :, 2] - paths[:, :, 2]
    assert np.all(gap > 0)
    floor, cone = limits(child, parent[:, :, 2] * units_per_pixel,
                         radius_angle=corrected)
    cosine = (-child * delta).sum(2) / np.maximum(length(child)*length(delta), 1e-9)
    angle = np.arccos(cosine.clip(-1, 1))
    # Average first-pass density over a window in squared gap travel and angle.
    def support(value, low, high, tolerance):
        a = np.maximum(value - tolerance, low)
        b = np.minimum(value + tolerance, high)
        width = high - low
        mass = np.where(width > 1e-10, np.maximum(0, b-a)/np.maximum(width, 1e-10),
                        (abs(value-high) <= tolerance).astype(float))
        return np.log(.01 + mass / (2*tolerance))
    radial = support((length(delta)/gap)**2, floor, 1., .08)
    angular = support(angle, -cone, cone, np.deg2rad(10))
    joint = (radial + angular).mean(1)
    return np.column_stack([radial, angular, joint]) / 5
