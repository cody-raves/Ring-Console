"""Offline R3 disk terrain comparison against the outward challenger."""
from functools import lru_cache

import cv2
import numpy as np

from replay import combined_field, gap_travel_check, grid_learning_curve, hybrid, side_rank, transfer_field
from replay.recent_heading import norm, unit, score, report
if __package__:
    from . import outward_probe
else:
    import outward_probe


@lru_cache(maxsize=2)
def fields(key):
    valid, terrain, clearance, distance = hybrid.layers(key)
    radius = 120 if key == "WE" else 106
    layers = []
    for layer in (valid, ~terrain, valid & ~terrain, np.minimum(clearance/50, 1), np.clip(distance/50, -1, 1)):
        for factor in (.5, 1., 1.5):
            r = int(radius*factor)
            yy, xx = np.mgrid[-r:r+1, -r:r+1]
            kernel = (xx**2+yy**2 <= r*r).astype("float32")
            layers.append(cv2.filter2D(layer.astype("float32"), -1, kernel/kernel.sum(),
                                       borderType=cv2.BORDER_CONSTANT))
    return np.stack(layers, -1)


def side(v):
    return np.column_stack([-v[:, 1], v[:, 0]])


def features(key, pairs, calls):
    p = pairs[:, 1, :2]
    v = calls[:, :2] - p
    grid = fields(key)

    def sample(q):
        i, j = np.rint(q).astype(int).clip(0, 1354).T
        return grid[j, i]

    return (sample(p + .9*v + .45*side(v)) - sample(p + .9*v - .45*side(v)))*5


def variants(key, bank, x, z):
    designs, targets = [], []
    for fold in range(5):
        mask = np.arange(len(bank)) % 5 == fold
        pairs = bank[mask, :2]
        p = pairs[:, 1, :2]
        g = grid_learning_curve.estimate(key, 3, bank[~mask], pairs)
        designs.append(features(key, pairs, g))
        targets.append((side(unit(g[:, :2]-p))*unit(bank[mask, 2, :2]-p)).sum(1))
    a, y = np.vstack(designs), np.concatenate(targets)
    p = x[:, 1, :2]
    v = z[:, :2] - p
    for reg in (2, 20, 100):
        coef = np.linalg.solve(a.T@a + reg*np.eye(a.shape[1]), a.T@y)
        turn = features(key, x, z)@coef
        yield np.column_stack([p + unit(v+side(v)*turn[:, None])*norm(v)[:, None], z[:, 2]])


def check(key, split):
    rows = []
    for bank, x, y in gap_travel_check.cases(key, 3, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, 3, x, split)
            if key == "SP":
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, 3, bank, x)
        ref = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        rows.append(np.column_stack([score(g, y) for g in (ref, *variants(key, bank, x, ref))]))
    return np.vstack(rows)


if __name__ == "__main__":
    print("Outward | ridge 2 | ridge 20 | ridge 100")
    for key in ("WE", "SP"):
        groups = [check(key, s) for s in ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")]
        for name, data in (("mixed", groups[:6]), ("S31", groups[4:6]), ("latest", groups[5:6]),
                           ("gameplay", groups[6:])):
            report(key+" "+name, np.vstack(data))
