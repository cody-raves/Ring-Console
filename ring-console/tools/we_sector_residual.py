"""R3: transport signed errors within a map sector; private replay."""
import numpy as np
if __package__:
    from . import alpha_gate as a, fresh_local as f
else:
    import alpha_gate as a, fresh_local as f


def sector(points):
    x, y = (points-677.5).T
    return np.floor(np.arctan2(y,x)*4/np.pi+.5).astype(int)%8


def candidates(train, x, z):
    p = x[:, 1, :2]
    q = train[:, 3:5]
    move = z[:, :2]-p
    err = train[:, 9:11]-train[:, 6:8]
    # Clip large errors to avoid letting a single reversal dominate.
    err /= np.maximum(1, a.norm(err)[:, None]/35)
    prior = train[:, 6:8]-q
    room = x[:, 1, 2:]-z[:, 2:]
    yield z
    for frame in (False, True):
        if frame:
            u = a.unit(prior)
            em = (u*err).sum(1)
            et = (u[:, 0]*err[:, 1]-u[:, 1]*err[:, 0])
        for width in (0, 80, 160):
            if width:
                w = np.exp(-.5*(a.norm(p[:, None]-q)/width)**2)
            else:
                w = (sector(p)[:, None]==sector(q)).astype(float)
            w /= 4+w.sum(1, keepdims=True)
            if frame:
                u = a.unit(move)
                adjust = (w@em)[:, None]*u+(w@et)[:, None]*u[:, ::-1]*[-1, 1]
            else:
                adjust = w@err
            step = move+adjust
            yield np.c_[p+step/np.maximum(1, a.norm(step)[:, None]/room), z[:, 2]]


def evaluate(s, train):
    rows = []
    for b, x, y, z, _ in a.ladder.phase.batches('WE', 3, s):
        if s=='gameplay':
            d, _ = f.collect('WE', 3)
            x, y = d[:, :2], d[:, 2]
            z = f.frame_shift.forecast('WE', 3, x, s)
        history = train if s in a.ladder.TEST else a.crossfit(b)
        calls = list(candidates(history, x, z))
        for c in calls:
            assert np.all(a.norm(c[:, :2]-x[:, 1, :2])+c[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([a.score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == '__main__':
    train = np.vstack(list(map(a.development, a.ladder.phase.TRAIN)))
    for group in (train, np.vstack(list(map(a.development, a.ladder.TEST[:2])))):
        base = a.score(group[:, 6:9], group[:, 9:])
        print('E clockwise', [a.ladder.summary(base[sector(group[:, 3:5])==i]) for i in range(8)])
    dev = np.vstack([evaluate(s, None) for s in a.ladder.phase.TRAIN])
    idx = 1+dev[:, 1:].mean(0).argmax()
    hand = evaluate('gameplay', train)
    recent = np.vstack([evaluate(s, train) for s in a.ladder.TEST[:2]])
    for d in (dev, hand, recent, np.vstack([evaluate('S30S1', None), dev, recent])):
        print(idx, (100*d.mean(0)).round(3), [a.ladder.summary(v) for v in d[:, [0, idx]].T], flush=True)
