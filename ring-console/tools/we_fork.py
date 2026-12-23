"""Reduce travel where nearby historical R3 pulls split in opposite directions."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import we_sector_residual as r
else:
    import we_sector_residual as r


def variants(b, x, z):
    p = x[:, 1, :2]
    prev = b[:, 1, :2]
    v = unit(b[:, 2, :2]-prev)
    step = z[:, :2]-p
    yield z
    for width in (35, 70):
        w = np.exp(-.5*(norm(p[:, None]-prev)/width)**2)
        # Expected opposition between two distinct local examples.
        mass = w.sum(1)**2 - (w*w).sum(1)
        odds = ((w @ (v@v.T < -.5))*w).sum(1)/(mass+2)
        for scale in (.5, 1.):
            yield np.c_[p+step*(1-scale*odds[:, None]), z[:, 2]]


def evaluate(s):
    rows = []
    for b, x, y, z, _ in r.a.ladder.phase.batches('WE', 3, s):
        if s=='gameplay':
            d, _ = r.f.collect('WE', 3)
            x, y = d[:, :2], d[:, 2]
            z = r.f.frame_shift.forecast('WE', 3, x, s)
        calls = list(variants(b, x, z))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([r.sector(x[:, 1, :2]), *[score(c, y) for c in calls]]))
    return np.vstack(rows)


if __name__ == '__main__':
    dev = np.vstack([evaluate(s) for s in r.a.ladder.phase.TRAIN])
    idx = 2+dev[:, 2:].mean(0).argmax()
    hand = evaluate('gameplay')
    recent = np.vstack([evaluate(s) for s in r.a.ladder.TEST[:2]])
    for d in (dev, hand, recent, np.vstack([evaluate('S30S1'), dev, recent])):
        for group in (d, d[d[:, 0]==2]):
            if len(group):
                print(idx, [r.a.ladder.summary(v) for v in group[:, [1, idx]].T])
