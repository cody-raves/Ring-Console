"""Offline rolling S31: compare matched residual fits with two vs all visible rings."""
from unittest.mock import patch

import numpy as np

from replay import combined_field, forward_data, transfer_field
from replay.recent_heading import norm, score, unit


def frame(x, calls):
    p = x[:, -1, :2]
    axis = unit(calls[:, :2] - p)
    return np.stack((axis, np.column_stack((-axis[:, 1], axis[:, 0]))), axis=1)


def features(x, calls, full):
    basis = frame(x, calls)
    p = x[:, -1, :2]
    moves = np.diff(x[:, :, :2], axis=1) / -np.diff(x[:, :, 2:], axis=1)
    last = moves[:, -1]
    cols = [p, (p - 677.5)[:, None, :] @ basis.transpose(0, 2, 1),
            norm(calls[:, :2] - p), last, (basis * last[:, None]).sum(2), norm(last)]
    if full:
        steps = unit(moves)
        a, b = steps[:, :-1], steps[:, 1:]
        cross = a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]
        dot = (a*b).sum(2)
        angle = np.arctan2(cross, dot).sum(1)
        approach = unit(p - x[:, 0, :2])
        cols.extend([moves[:, :-1] @ basis.transpose(0, 2, 1), norm(moves[:, :-1]),
                     cross, dot, np.sin(angle), np.cos(angle),
                     (basis * approach[:, None]).sum(2)])
    return np.hstack([c.reshape(len(x), -1) for c in cols])


def check(key, t, split):
    _, x, y, _ = forward_data.cases(key, split, t)
    calls = combined_field.predict(key, t, x[:, -2:], split)
    public, extra = transfer_field.banks(key, split)
    bank = np.vstack((extra, public))
    train, truth = bank[:, :t-1], bank[:, t-1]
    oof = np.empty_like(truth)
    folds = np.random.default_rng(431).permutation(len(bank)) % 4
    for fold in range(4):
        test = folds == fold
        parts = public[~test[len(extra):]], extra[~test[:len(extra)]]
        with patch.object(transfer_field, "banks", return_value=parts):
            oof[test] = combined_field.predict(key, t, train[test, -2:], split)

    error = (truth[:, :2] - oof[:, :2]) / (train[:, -1, 2:] - oof[:, 2:])
    labels = (frame(train, oof) * error[:, None]).sum(2)
    scores = [score(calls, y)]
    for full in (False, True):
        f, g = features(train, oof, full), features(x, calls, full)
        mean, scale = f.mean(0), f.std(0).clip(min=1e-6)
        f, g = (f-mean)/scale, (g-mean)/scale
        coef = np.linalg.solve(f.T @ f + len(f)*np.eye(f.shape[1]), f.T @ labels)
        # Shared, conservative half-step in the forecast-aligned frame.
        delta = ((labels.mean(0) + g @ coef)[:, :, None] * frame(x, calls)).sum(1)
        reach = x[:, -1, 2:] - calls[:, 2:]
        p = x[:, -1, :2]
        step = (calls[:, :2] - p)/reach + .5*delta
        z = calls.copy()
        z[:, :2] = p + reach*step/np.maximum(1., norm(step)[:, None])
        scores.append(score(z, y))
    return np.column_stack(scores)


def report(label, a):
    diff = 100*(a[:, 2]-a[:, 1])
    interval = np.percentile(np.random.default_rng(431).choice(
        diff, (5000, len(a))).mean(1), [2.5, 97.5])
    print(label, len(a), (100*a.mean(0)).round(3), "miss", (a < .3).sum(0),
          "hits", (a >= .8).sum(0), "full-pair pp", round(diff.mean(), 3), interval.round(3))


if __name__ == "__main__":
    print("Combined | pair residual | full residual")
    for target in (4, 5):
        maps = []
        for key in ("WE", "SP"):
            rows = np.vstack([check(key, target, s) for s in ("S31S1", "S31S2")])
            report(f"R{target} {key}", rows)
            maps.append(rows)
        report(f"R{target} both", np.vstack(maps))
