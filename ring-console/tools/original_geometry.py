"""Raw R3 construction from ccamfpsApex's Endzone & Ring Prediction wiki.

https://github.com/ccamfpsApex/ApexLegendsGuide/wiki/Endzone-%26-Ring-Prediction
"""
import numpy as np


def candidates(x):
    """Return (n, 4, 2) endpoints from (n, 2, 3) R1/R2 (cx, cy, r) rows.

    Order: primary addition, primary subtraction, alternate addition,
    alternate subtraction. Apply the guide's shorter-first preference to R3;
    ties favor the map-center construction. No terrain or feasibility filter.
    """
    rings = np.asarray(x, dtype=float)
    if rings.ndim != 3 or rings.shape[1:] != (2, 3):
        raise ValueError("expected (n, 2, 3) R1/R2 circles")
    c1, c2 = rings[:, 0, :2], rings[:, 1, :2]
    radial = c1 - 677.5
    distance = np.linalg.norm(radial, axis=1)
    # A perfectly centered R1 defines no axis: all endpoints collapse to C2.
    axis = radial / np.where(distance == 0, 1, distance)[:, None]

    # Signed coordinates of the R2 chord on the map-center -> C1 axis.
    offset = c2 - 677.5
    mid = (offset * axis).sum(axis=1)
    lateral = offset[:, 0] * axis[:, 1] - offset[:, 1] * axis[:, 0]
    disc = rings[:, 1, 2] ** 2 - lateral ** 2
    half = np.sqrt(np.maximum(0, disc))
    low, high = mid - half, mid + half

    # Interpret both as finite segments, keeping the portion before R2.
    # A miss keeps the entire segment; a start inside R2 leaves zero.
    center = np.where((disc >= 0) & (high >= 0), np.clip(low, 0, distance), distance)
    rim = distance - rings[:, 0, 2]
    # Nearest R1 rim -> map center reverses direction for an exterior origin.
    forward = np.where((disc >= 0) & (high >= rim), np.clip(low, rim, 0), 0)
    backward = np.where((disc >= 0) & (low <= rim), np.clip(high, 0, rim), 0)
    edge = np.where(rim <= 0, forward, backward) - rim

    first = center <= np.abs(edge)
    primary = np.where(first, center, edge)
    alternate = np.where(first, edge, center)
    # C1 + V2 +/- V1 = C2 +/- V1, including V2 - V1 for a counterpull.
    lengths = np.stack((primary, -primary, alternate, -alternate), axis=1)
    return c2[:, None, :] + lengths[:, :, None] * axis[:, None, :]
