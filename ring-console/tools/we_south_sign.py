"""R3 signed horizontal travel in the previously identified southern sector."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from . import we_sector_residual as r
else:
    import we_sector_residual as r


def predict(b, x, z):
    p = x[:, 1, :2]
    q = b[:, 1, :2]
    step = b[:, 2, :2]-q
    base = z[:, :2]-p
    sign = np.sign(step[:, 0])
    incoming = p-x[:, 0, :2]
    prior = q-b[:, 0, :2]
    distance = norm(p[:, None]-q)
    approach = norm(incoming[:, None]-prior)
    south = r.sector(p)==2
    yield z, np.sign(base[:, 0])
    for extra in (False, True):
        w = np.exp(-.5*((distance/50)**2+extra*(approach/75)**2))
        vote = (w@sign)/(w@abs(sign)+.5)
        for limit in (0., .35):
            change = south & (vote*base[:, 0]<0) & (abs(vote)>limit)
            call = z.copy()
            call[change, 0] = p[change, 0]-base[change, 0]
            yield call, np.sign(vote)


def evaluate(s):
    rows = []
    for b, x, y, z, _ in r.a.ladder.phase.batches('WE', 3, s):
        if s=='gameplay':
            d, _ = r.f.collect('WE', 3)
            x, y = d[:, :2], d[:, 2]
            z = r.f.frame_shift.forecast('WE', 3, x, s)
        calls, votes = zip(*predict(b, x, z))
        for c in calls:
            np.testing.assert_allclose(norm(c[:, :2]-x[:, 1, :2]), norm(z[:, :2]-x[:, 1, :2]))
        truth = y[:, 0]-x[:, 1, 0]
        rows.append(np.column_stack([r.sector(x[:, 1, :2]), truth, *votes[::2],
                                    *[score(c, y) for c in calls]]))
    return np.vstack(rows)


if __name__ == '__main__':
    dev = np.vstack([evaluate(s) for s in r.a.ladder.phase.TRAIN])
    hand = evaluate('gameplay')
    recent = np.vstack([evaluate(s) for s in r.a.ladder.TEST[:2]])
    for d in (dev, hand, recent, np.vstack([evaluate('S30S1'), dev, recent])):
        south = d[d[:, 0]==2]
        clear = south[abs(south[:, 1])>=10]
        print(len(d), 'correct signs', len(clear), (clear[:, 2:5]*clear[:, 1:2]>0).sum(0),
              'south', (100*south[:, 5:].mean(0)).round(2),
              'all', [r.a.ladder.summary(c) for c in d[:, 5:].T])
