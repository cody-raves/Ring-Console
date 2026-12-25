"""Reverse expansion from R5 proposals. Uses sibling r5_geometry.py."""
import numpy as np
from r5_geometry import expand, length


def backwards(endings, radii, scale, seed, corrected=True):
    """Return (n,5,2) centers ordered R1 to R5 on the 1355 grid."""
    rng = np.random.default_rng(seed)
    point = (endings - 677.5) * scale
    chain = [endings]
    for j in (3, 2, 1, 0):
        point = expand(rng, point, radii[j]*scale, radii[j+1]*scale,
                       radius_angle=corrected)
        chain.append(point/scale + 677.5)
    paths = np.stack(chain[::-1], axis=1)
    assert np.all(length(np.diff(paths, axis=1)) <= -np.diff(radii)+1e-6)
    return paths


def filter_opening(paths, observed, radii, reject):
    feasible = length(paths[:, 2] - observed[1, :2]) + radii[2] <= observed[1, 2]+1e-7
    error = length(paths[:, :2] - observed[None, :, :2])
    cost = ((error / [70, 32])**2).sum(1)
    if reject:
        # Keep the closest quarter by joint opening error, with a 64-path floor.
        ix = np.flatnonzero(feasible)
        keep = ix[np.argsort(cost[ix], kind='stable')[:max(64, len(ix)//4)]]
        feasible[:] = False
        feasible[keep] = True
    return feasible, cost
