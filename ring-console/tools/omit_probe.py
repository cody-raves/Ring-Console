"""Test sensitivity to which historical paths are omitted. Private replay."""
import numpy as np
from replay import grid_learning_curve as lc
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def calls(k, bank, x, z, t):
    p = x[:, 1, :2]
    r = z[:, :2]-p
    full = unit(lc.estimate(k, t, bank, x)[:, :2]-p)
    rng = np.random.default_rng(204)
    corrections = []
    for trial in range(6):
        order = np.arange(len(bank)) if trial == 0 else rng.permutation(len(bank))
        draws = [unit(lc.estimate(k, t, bank[order%5 != i], x)[:, :2]-p) for i in range(5)]
        change = np.median(draws, axis=0)-full
        corrections.append(change)
        yield turn(z, p, r, change)
    yield turn(z, p, r, np.mean(corrections[1:], axis=0))


def turn(z, p, r, change):
    d = unit(r)+2*change
    heading = np.where((norm(d)>1e-8)[:, None], unit(d), unit(r))
    return np.c_[p+heading*norm(r)[:, None], z[:, 2]]


if __name__ == "__main__":
    for t in (3, 4, 5):
        for splits in (("S31S1", "S31S2"), ("gameplay",), ("S30S2", "PL", "Playoffs")):
            rows = []
            for k in ("WE", "SP"):
                for s in splits:
                    for bank, x, y, z, _ in batches(k, t, s):
                        forecasts = [z, *calls(k, bank, x, z, t)]
                        rows.append(np.column_stack([score(o, y) for o in forecasts]))
            a = np.vstack(rows)
            print(t, splits[0], len(a), (100*a.mean(0)).round(3),
                  (a>=.8).sum(0), (a<.3).sum(0), flush=True)
