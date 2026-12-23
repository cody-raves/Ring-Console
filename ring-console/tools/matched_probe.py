"""Paired replay and gameplay-matched geography control. Requires private harness."""
from unittest.mock import patch
import numpy as np
from scipy.optimize import linear_sum_assignment
from replay import (combined_field, direction_blind, gap_travel_check, grid_learning_curve,
                    side_rank, transfer_check, transfer_field, we_atlas)
from replay.recent_heading import score, norm
from ring_console import vision
if __package__:
    from . import outward_probe
else:
    import outward_probe


def central_archive(t):
    rows = []
    for split in ("S30S1", "S30S2", "PL", "Playoffs"):
        for bank, x, y in gap_travel_check.cases("WE", t, split):
            inner = norm(x[:, 1, :2]-677.5)<200
            if not inner.any():
                continue
            x, y = x[inner], y[inner]
            z = grid_learning_curve.estimate("WE", t, bank, x)
            if t==3:
                z = outward_probe.extend(bank, x, outward_probe.adjust("WE", bank, x, z))
            with patch.object(vision, "playable_fraction", we_atlas.disk_fraction):
                base = np.array([direction_blind.default("WE", [vision.RingCircle(i, *c)
                                 for i, c in enumerate(pair, t-2)]) for pair in x])
            rows.extend(zip(score(base, y), score(z, y)))
    return np.array(rows)


def run(key, t, split):
    cases = transfer_check.inputs(key, t, split)
    x = np.asarray([p for _, p, _ in cases])
    y = np.asarray([a for _, _, a in cases])
    z = combined_field.predict(key, t, x, split)
    if t == 3:
        if key == "SP":
            z = side_rank.predict(x, z, split)
        bank = np.vstack(transfer_field.banks(key, split))
        z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
    with patch.object(vision, "playable_fraction", we_atlas.disk_fraction):
        base = np.array([direction_blind.default(key, [vision.RingCircle(i, *c)
                         for i, c in enumerate(pair, t-2)]) for pair in x])
    # Exploratory switch, motivated by already-inspected gameplay.
    inner = norm(x[:, 1, :2]-677.5) < 200
    switch = np.where(inner[:, None] & (key=="WE"), base, z)
    return x, np.column_stack([score(call, y) for call in (base, z, switch)])


def control(archive, hand, n=3):
    def features(x):
        p = x[:, 1, :2]
        move = (p-x[:, 0, :2])/(x[:, 0, 2:]-x[:, 1, 2:])
        return np.column_stack([p/100, move])
    query = np.repeat(features(hand), n, axis=0)
    cost = norm(query[:, None]-features(archive))
    rows, cols = linear_sum_assignment(cost)
    if len(rows)!=len(query) or len(set(cols))!=len(query):
        raise ValueError("Incomplete or reused control")
    return cols, norm(np.repeat(hand[:, 1, :2], n, axis=0)-archive[cols, 1, :2])


def report(label, a):
    print(label, len(a), (100*a.mean(0)).round(3), (a>=.8).sum(0), (a<.3).sum(0),
          "better", (a[:, 1]>a[:, 0]).sum(), flush=True)


if __name__ == "__main__":
    for t in (3, 4, 5):
        report("WE central S30 R"+str(t), central_archive(t))
        groups = []
        for k in ("WE", "SP"):
            x, a = [np.concatenate(v) for v in zip(*(run(k, t, s) for s in ("S31S1","S31S2")))]
            h, b = run(k, t, "gameplay")
            ids, d = control(x, h)
            groups.append((a, b, a[ids]))
            print(k, t, "parent median/max", np.round([np.median(d), d.max()], 1))
            for name, values in zip(("S31","hand","matched"), groups[-1]):
                report(name, values)
        for name, values in zip(("S31","hand","matched"), zip(*groups)):
            report("Both R"+str(t)+" "+name, np.vstack(values))
