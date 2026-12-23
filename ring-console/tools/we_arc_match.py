"""Across-map R3: compare terrain at equal bearings relative to incoming pulls."""
import numpy as np
from replay import hybrid
from replay.recent_heading import norm, unit, score
if __package__:
    from . import we_sector_residual as r
else:
    import we_sector_residual as r


def signature(x):
    p = x[:, 1, :2]
    axis = unit(p-x[:, 0, :2])
    frame = np.stack([axis, axis[:, ::-1]*[-1, 1]], axis=2)
    rays = np.einsum('nij,kj->nki', frame, hybrid.UNIT[::3])
    _, _, clearance, valid = hybrid.layers('WE')
    features = []
    for radius in (65, 110, 160):
        i, j = np.clip(np.rint(p[:, None]+radius*rays), 0, 1354).astype(int).transpose(2,0,1)
        features.extend([np.minimum(clearance[j,i]/40, 1), np.clip(valid[j,i]/40, -1, 1)])
    return frame, np.column_stack(features)


def variants(b, x, z):
    yield z
    p, q = x[:, 1, :2], b[:, 1, :2]
    f, a = signature(x)
    g, c = signature(b[:, :2])
    v = unit(b[:, 2, :2]-q)
    local = np.einsum('nij,ni->nj', g, v)
    d = norm(a[:, None]-c)/np.sqrt(c.shape[1])
    distance = norm(p[:, None]-q)
    base = z[:, :2]-p
    for width in (100., 350.):
        cost = (distance/width)**2
        cost[distance<50] = np.inf
        for strength in (5., 15.):
            w = np.exp(-.5*cost - strength*d)
            vote = np.einsum('nij,nj->ni', f, w@local/np.maximum(w.sum(1, keepdims=True), 1e-9))
            # Remove tendency to continue straight when all examples point forward.
            avg = np.einsum('nij,j->ni', f, local.mean(0))
            direction = unit(unit(base)+.35*(vote-avg))
            yield np.c_[p+norm(base)[:, None]*direction, z[:, 2]]


def evaluate(s):
    rows = []
    for b, x, y, z, _ in r.a.ladder.phase.batches('WE', 3, s):
        if s=='gameplay':
            d, _ = r.f.collect('WE', 3)
            x, y = d[:, :2], d[:, 2]
            z = r.f.frame_shift.forecast('WE', 3, x, s)
        calls = list(variants(b, x, z))
        for c in calls:
            np.testing.assert_allclose(norm(c[:, :2]-x[:, 1, :2]), norm(z[:, :2]-x[:, 1, :2]))
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == '__main__':
    dev = np.vstack([evaluate(s) for s in r.a.ladder.phase.TRAIN])
    idx = 1+dev[:, 1:].mean(0).argmax()
    hand = evaluate('gameplay')
    recent = np.vstack([evaluate(s) for s in r.a.ladder.TEST[:2]])
    for d in (dev, hand, recent, np.vstack([evaluate('S30S1'), dev, recent])):
        print(idx, [r.a.ladder.summary(v) for v in d.T])
