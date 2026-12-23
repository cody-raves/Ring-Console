"""Estimate R5 from measured pairs then recover R4 from similar R5 bearings."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import region_first, bravo_we4 as bravo
else:
    import region_first, bravo_we4 as bravo


def basis(d):
    h = unit(d)
    return np.stack([h, h[:, ::-1]*[-1, 1]], axis=2)


def predict(bank, x, z):
    p = x[:, 1, :2]
    q = bank[:, 2, :2]
    line = bank[:, 4, :2]-q
    aligned = np.einsum('bi,bij->bj', bank[:, 3, :2]-q, basis(line))
    for width in (35, 75):
        end, _ = region_first.region(bank, x, 4, width)
        d = end-p
        cost = (norm(q-p[:, None])/120)**2 + ((norm(line)-norm(d)[:, None])/15)**2
        w = np.exp(-.5*(cost-cost.min(1, keepdims=True)))
        step = np.einsum('nij,nj->ni', basis(d), w@aligned/w.sum(1, keepdims=True))
        step /= np.maximum(1, norm(step)[:, None]/(x[:, 1, 2:]-z[:, 2:]))
        for gain in (.25, 1.):
            yield np.c_[z[:, :2]+gain*(p+step-z[:, :2]), z[:, 2]]


def test(split):
    rows = []
    for b, x, y, z in bravo.batches(split):
        calls = [z, *predict(b, x, z)]
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2]<=x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == '__main__':
    hand = test('gameplay')
    dev = np.vstack([test(s) for s in bravo.ladder.phase.TRAIN])
    recent = np.vstack([test(s) for s in bravo.ladder.TEST[:2]])
    for a in (hand, dev, recent, np.vstack([recent, dev, test('S30S1')])):
        print([bravo.ladder.summary(c) for c in a.T])
