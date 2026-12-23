"""Simulate from historical R5 outward, then condition on the observed pair."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def simulate(bank, rng, copies=24):
    radii = np.median(bank[:, :, 2], axis=0)
    path = np.empty((len(bank)*copies, 5, 2))
    path[:, 4] = np.repeat(bank[:, 4, :2], copies, axis=0) + rng.normal(0, 10, (len(path), 2))
    for j in range(4, 0, -1):
        # Locally resample each outward step independently; no query labels.
        from scipy.spatial import cKDTree
        d, ids = cKDTree(bank[:, j, :2]).query(path[:, j], k=min(16, len(bank)))
        weights = np.exp(-.5*(d**2-d[:, :1]**2)/(35+10*(4-j))**2)
        cdf = np.cumsum(weights, axis=1)
        index = (cdf < rng.random((len(path), 1))*cdf[:, -1:]).sum(1)
        source = bank[ids[np.arange(len(path)), index]]
        step = source[:, j-1, :2] - source[:, j, :2]
        path[:, j-1] = path[:, j] + step/np.maximum(1, norm(step)[:, None]/(radii[j-1]-radii[j]))
    assert np.all(norm(np.diff(path, axis=1)) <= -np.diff(radii)+1e-6)
    return path


def predictions(path, x, z, t):
    yield z
    p = x[:, 1, :2]
    room = x[:, 1, 2:] - z[:, 2:]
    q = path[:, t-2]
    moves = path[:, t-1]-q
    diff = norm(p[:, None]-q)**2
    prev = norm(x[:, None, 0, :2]-path[:, t-3])**2
    for cost in (diff, diff+.25*prev):
        w = np.exp(-.5*(cost-cost.min(1, keepdims=True))/25**2)
        delta = w @ moves/w.sum(1, keepdims=True)
        for gain in (.25, 1.):
            v = (1-gain)*(z[:, :2]-p)+gain*delta
            yield np.c_[p+v/np.maximum(1, norm(v)[:, None]/room), z[:, 2]]
    # Compare the densest movement cluster with the average using both inputs.
    for _ in range(6):
        local = w * np.exp(-.5*(norm(moves-delta[:, None])/(.35*room))**2)
        delta = local @ moves/local.sum(1, keepdims=True)
    v = .75*(z[:, :2]-p)+.25*delta
    yield np.c_[p+v/np.maximum(1, norm(v)[:, None]/room), z[:, 2]]


def evaluate(t, s, seed=138):
    rng = np.random.default_rng(seed)
    rows = []
    for bank, x, y, ref, _ in f.ladder.phase.batches('WE', t, s):
        if s == 'gameplay':
            a, _ = f.collect('WE', t)
            x, y = a[:, :2], a[:, 2]
            z = f.frame_shift.forecast('WE', t, x, s)
        else:
            z = list(f.ladder.phase.options(bank, x, ref, t))[f.ladder.INDEX['WE', t]]
        calls = list(predictions(simulate(bank, rng), x, z, t))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


def run(t):
    for name, splits in [('hand', ['gameplay']), ('S31', ['S31S1','S31S2']),
                         ('older', ['S30S1', *f.ladder.phase.TRAIN])]:
        a = np.vstack([evaluate(t, s) for s in splits])
        if name == 'S31':
            recent = a
        if name == 'older':
            name, a = 'mixed', np.vstack([a, recent])
        print(t, name, [f.ladder.summary(c) for c in a.T], flush=True)


if __name__ == '__main__':
    for target in (3, 4, 5):
        run(target)
