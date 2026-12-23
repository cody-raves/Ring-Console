"""Offline R3 reverse-bearing experiment. Requires the private replay harness."""
import numpy as np

from replay import combined_field, grid_learning_curve, side_rank, transfer_check, transfer_field
from replay.recent_heading import norm, score, unit


def side(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def features(bank, pairs, calls):
    """Recover implied R3 bearings by undoing older R2→late deflections."""
    p = pairs[:, 1, :2]
    h = unit(calls[:, :2] - p)
    start = bank[:, 1, :2]
    early = unit(bank[:, 2, :2] - start)
    distance = norm(p[:, None] - start)
    turn = norm(unit(p - pairs[:, 0, :2])[:, None] - unit(start - bank[:, 0, :2]))
    columns = []
    for stage in (2, 3, 4):
        end = bank[:, stage, :2]
        old = end - start
        new = end - p[:, None]
        # Complex rotation mapping old endpoint ray back to old R3 heading.
        cos = (unit(old) * early).sum(-1, keepdims=True)
        sin = (side(unit(old)) * early).sum(-1, keepdims=True)
        ray = unit(new)
        inferred = cos * ray + sin * side(ray)
        stretch = norm(new) - norm(old)
        for width in (30., 80.):
            weights = np.exp(-.5*((distance/width)**2 + (stretch/35.)**2))
            for w in (weights, weights*np.exp(-.5*(turn/.65)**2)):
                for direction in ([ray] if stage == 2 else [ray, inferred]):
                    vote = (w[..., None]*direction).sum(1)/(.5+w.sum(1, keepdims=True))
                    columns.append((vote*side(h)).sum(-1))
    return np.column_stack(columns)


def trial(key, bank, pairs, calls):
    # Learn a small tangent adjustment using held-out historical rows only.
    design, labels = [], []
    for fold in range(5):
        mask = np.arange(len(bank)) % 5 == fold
        train, x, y = bank[~mask], bank[mask, :2], bank[mask, 2, :2]
        z = grid_learning_curve.estimate(key, 3, train, x)
        p = x[:, 1, :2]
        design.append(features(train, x, z))
        labels.append((unit(y-p)*side(unit(z[:, :2]-p))).sum(-1))
    test = features(bank, pairs, calls)
    p = pairs[:, 1, :2]
    v = calls[:, :2] - p
    for count in (4, test.shape[1]):
        a = np.vstack(design)[:, :count]
        beta = np.linalg.solve(a.T@a + 3*np.eye(count), a.T@np.concatenate(labels))
        angle = np.clip(test[:, :count]@beta, -.35, .35)[:, None]
        result = calls.copy()
        result[:, :2] = p + np.cos(angle)*v + np.sin(angle)*side(v)
        yield result


def check(key, split):
    _, pairs, answers = zip(*transfer_check.inputs(key, 3, split))
    x = np.asarray(pairs, float)
    bank = np.vstack(transfer_field.banks(key, split))
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
    return np.column_stack([score(c, answers) for c in (z, *trial(key, bank, x, z))])


def report(label, scores):
    ref, control, full = scores.T
    delta = full - ref
    # Descriptive case-resampling intervals, not independent season replications.
    idx = np.random.default_rng(31).integers(len(ref), size=(5000, len(ref)))
    interval = np.percentile(delta[idx].mean(1)*100, [2.5, 97.5])
    print(label, len(ref), "ref / R3-only / reverse (%)", np.round(scores.mean(0)*100, 3),
          "vs R3-only pp", round((full-control).mean()*100, 3),
          "vs ref 95% CI pp", interval.round(3),
          "paired pp", round(delta.mean()*100, 3), "wins/losses", sum(delta>0), sum(delta<0),
          ">=80%", (scores>=.8).sum(0), "<30%", (scores<.3).sum(0), flush=True)


def main():
    pooled = {"S31": [], "gameplay": []}
    for key in ("WE", "SP"):
        atlas = []
        for split in ("S31S1", "S31S2", "gameplay"):
            result = check(key, split)
            report(key+" "+split, result)
            pooled["gameplay" if split == "gameplay" else "S31"].append(result)
            if split != "gameplay":
                atlas.append(result)
        report(key+" pooled S31", np.vstack(atlas))
    for group, results in pooled.items():
        report("Both "+group, np.vstack(results))


if __name__ == "__main__":
    main()
