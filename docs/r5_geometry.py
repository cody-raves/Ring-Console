"""Independent NumPy reconstruction of the default no-override R5R geometry.
Coordinates relative to world origin in game units. Not a game integration.
"""
import numpy as np

RADII = (20000, 13000, 8000, 4000, 2000, 1)
MULT = (1, 1, 1, 1, .2, 0)


def length(x):
    return np.linalg.norm(x, axis=-1)


def ray(a):
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def limits(child, radius, center=(0, 0), radius_angle=False):
    floor = np.clip((length(child - center) + radius - 30000) / 10000, 0, 1)
    # The call site passes the edge fraction, not the radius, to the angle helper.
    arg = radius if radius_angle else floor
    taper = np.clip((length(child) + arg - 30000) / 10000, 0, 1)
    return floor, np.pi * (1 - 2 * taper / 3)


def expand(rng, child, radius, smaller, multiplier=1, center=(0, 0),
           radius_angle=False, usable=None):
    """One earlier circle for each row of a batch, with optional center checks."""
    child = np.asarray(child, dtype=float)
    gap = np.broadcast_to(np.asarray(radius) - smaller, len(child))
    assert np.all(gap >= 0)
    floor, cone = limits(child, radius, center, radius_angle)
    heading = np.arctan2(-child[:, 1], -child[:, 0])
    result = child.copy()
    ids = np.arange(len(child))
    for attempt in range(108):
        angle = heading[ids] + cone[ids] * rng.uniform(-1, 1, len(ids))
        lo = floor[ids] if attempt < 36 else 0
        u = rng.uniform(lo, 1 if attempt < 72 else .2, len(ids))
        step = gap[ids] * multiplier * np.sqrt(u)
        q = child[ids] + ray(angle) * step[:, None]
        good = np.ones(len(ids), bool)
        if usable is not None:
            good = (np.broadcast_to(radius, len(child))[ids] > 10000) | usable(q)
        result[ids[good]] = q[good]
        ids = ids[~good]
        if not len(ids):
            break
    return result


def simulate(rng, n, loot_bounds, nav_points=None, usable=None):
    """Default endpoint draw and reverse expansion. Supply eligible positions
    as a nearest-node approximation, or omit for the missing-node fallback.
    """
    from scipy.spatial import cKDTree
    low, high = np.asarray(loot_bounds, float)
    center = (low + high) / 2
    reach = length(high - low) / 2
    target = center + ray(rng.uniform(0, 2*np.pi, n)) * (reach*np.sqrt(rng.random(n)))[:, None]
    if nav_points is not None and len(nav_points):
        target = np.asarray(nav_points)[cKDTree(nav_points).query(target)[1]]
    path = []
    p, r = target, 0
    for i in reversed(range(len(RADII))):
        p = expand(rng, p, RADII[i], r, MULT[i], center, usable=usable)
        path.append(p)
        r = RADII[i]
    return np.stack(path[::-1], axis=1)


if __name__ == '__main__':
    rng = np.random.default_rng(931)
    pts = np.zeros((10000, 2))
    assert abs(length(expand(rng, pts, 1, 0)).mean() - 2/3) < .01
    assert np.array_equal(expand(rng, pts[:2], 1, 0, usable=lambda q: np.zeros(len(q), bool)), pts[:2])
    tracks = simulate(rng, 5000, [[-25000]*2, [25000]*2], [[100, 300]])
    assert np.all(tracks[:, -1] == [100, 300])
    assert np.all(length(np.diff(tracks, axis=1)) <= -np.diff(RADII)*np.array(MULT[:-1])+1e-7)
    print('geometry checks passed')
