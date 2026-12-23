"""Offline R3 heading probe. Run from the private replay root via python -m runpy or PYTHONPATH."""
import numpy as np

from replay import combined_field, grid_learning_curve, side_rank, transfer_check, transfer_field
from replay.recent_heading import unit, score


def perpendicular(v):
    return np.column_stack((-v[:, 1], v[:, 0]))


def axes(history, pairs, calls):
    p = pairs[:, 1, :2]
    heading = unit(calls[:, :2] - p)
    side = perpendicular(heading)
    features = []
    for ring, center in ((1, p), (2, calls[:, :2])):
        delta = history[None, :, ring, :2] - center[:, None]
        u = (delta * heading[:, None]).sum(2)
        v = (delta * side[:, None]).sum(2)
        for width in (40, 80, 140):
            w = np.exp(-.5 * (u*u + v*v) / width**2)
            mass = w.sum(1)
            w /= np.maximum(mass[:, None], 1e-12)
            a = u - (w*u).sum(1, keepdims=True)
            b = v - (w*v).sum(1, keepdims=True)
            # sin(2*axis angle) times eigenvalue contrast, damp sparse clouds.
            tilt = 2*(w*a*b).sum(1) / ((w*(a*a+b*b)).sum(1) + 1e-6)
            features.append(tilt * mass / (mass + 3))
    return np.column_stack(features)


def fit(key, history):
    design, response = [], []
    for fold in range(5):
        hold = np.arange(len(history)) % 5 == fold
        bank, pairs = history[~hold], history[hold, :2]
        z = grid_learning_curve.estimate(key, 3, bank, pairs)
        design.append(axes(bank, pairs, z))
        p = pairs[:, 1, :2]
        actual = unit(history[hold, 2, :2] - p)
        response.extend((actual * perpendicular(unit(z[:, :2]-p))).sum(1))
    x = np.vstack(design)
    return [np.linalg.solve(a.T@a + 4*np.eye(a.shape[1]), a.T@response)
            for a in (x[:, :3], x)]


def check(key, split):
    _, pairs, actual = zip(*transfer_check.inputs(key, 3, split))
    x = np.asarray(pairs, float)
    history = np.vstack(transfer_field.banks(key, split))
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
    design = axes(history, x, z)
    p = x[:, 1, :2]
    v = z[:, :2] - p
    scores = [score(z, actual)]
    for coef in fit(key, history):
        turn = np.clip(design[:, :len(coef)] @ coef, -.35, .35)[:, None]
        revised = z.copy()
        revised[:, :2] = p + v*np.cos(turn) + perpendicular(v)*np.sin(turn)
        scores.append(score(revised, actual))
    return np.column_stack(scores)


def report(label, values):
    print(label, len(values), 'mean %', (100*values.mean(0)).round(3),
          'delta pp', (100*(values[:, 1:] - values[:, :1]).mean(0)).round(3),
          'hits', (values >= .8).sum(0), 'misses', (values < .3).sum(0))


if __name__ == "__main__":
    print("reference, R2 axes, R2 + R3 axes")
    atlas = []
    for split in ("S31S1", "S31S2", "gameplay"):
        groups = []
        for key in ("WE", "SP"):
            groups.append(check(key, split))
            report(key + " " + split, groups[-1])
        report(split, np.vstack(groups))
        if split != "gameplay":
            atlas.extend(groups)
    report("S31", np.vstack(atlas))
