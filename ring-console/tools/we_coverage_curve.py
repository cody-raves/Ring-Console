"""Fixed test cohorts: compare random and spatial coverage sampling for WE."""
from unittest.mock import patch
import numpy as np
from replay import transfer_field
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def ordering(points, rng):
    n = len(points)
    order = [rng.integers(n)]
    nearest = np.full(n, np.inf)
    for _ in range(n-1):
        nearest = np.minimum(nearest, norm(points-points[order[-1]]))
        nearest[order] = -1
        order.append(nearest.argmax())
    return np.asarray(order)


def evaluate(t, s, repeats=6):
    banks = transfer_field.banks('WE', s)
    if s == 'gameplay':
        data, _ = f.collect('WE', t)
        x, y = data[:, :2], data[:, 2]
    else:
        _, x, y, _, _ = next(f.ladder.phase.batches('WE', t, s))

    def call(history):
        with patch.object(transfer_field, 'banks', return_value=history):
            z = f.frame_shift.forecast('WE', t, x, s)
        assert np.all(norm(z[:, :2]-x[:, 1, :2])+z[:, 2]<=x[:, 1, 2]+1e-5)
        return score(z, y)

    full = call(banks)
    np.testing.assert_allclose(full, score(f.frame_shift.forecast('WE', t, x, s), y))
    rng = np.random.default_rng(662)
    rows = []
    for _ in range(repeats):
        random = [rng.permutation(len(b)) for b in banks]
        space = [ordering(b[:, t-2, :2], rng) for b in banks]
        sample = []
        for fraction in (.25, .5):
            for indices in (random, space):
                subset = tuple(b[idx[:round(len(b)*fraction)]] for b, idx in zip(banks, indices))
                sample.append(call(subset))
        rows.append(np.stack([*sample, full]))
    return np.stack(rows)


def run(t):
    first, last, hand = [evaluate(t, s) for s in f.ladder.TEST]
    for name, a in [('hand', hand), ('S31', np.concatenate([first, last], axis=2))]:
        delta = 100*(a[:, 4]-a[:, 2]).mean(1)
        print(t, name, 'mean', (100*a.mean((0, 2))).round(2),
              'full minus random half', delta.round(2),
              'hits', (a>=.8).sum(2).mean(0).round(1), flush=True)


if __name__ == '__main__':
    for target in (3, 4, 5):
        run(target)
