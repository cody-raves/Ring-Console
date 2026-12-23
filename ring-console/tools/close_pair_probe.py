"""Descriptive close-pair audit and prospective-input travel correction. Private replay."""
import numpy as np
from replay import forward_data
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def pairs(key, t):
    b = forward_data.full(key)[0]
    x = b[:, t-3:t-1, :2]
    d = norm(x[:, None]-x).max(2)
    i, j = np.where(np.triu(d<=20, 1))
    return score(b[i, t-1], b[j, t-1])


def adjust(b, x, z, t):
    p = x[:, 1, :2]
    r = z[:, :2]-p
    room = x[:, 1, 2]-z[:, 2]
    u = norm(r)/room
    q = b[:, t-2, :2]
    v = b[:, t-1, :2]-q
    travel = norm(v)/(b[:, t-2, 2]-b[:, t-1, 2])
    distance = norm(p[:, None]-q)
    delta = norm(unit(r)[:, None]-unit(v))
    w = np.exp(-.5*((distance/40)**2+(delta/.5)**2))
    mean = (w@travel+u)/(w.sum(1)+1.)
    return np.c_[p+unit(r)*(room*np.clip(mean, 0, 1))[:, None], z[:, 2]]


def check(key, split):
    rows = []
    for b, x, y, z, _ in batches(key, 3, split):
        short = norm(z[:, :2]-x[:, 1, :2]) < .7*(x[:, 1, 2]-z[:, 2])
        new = adjust(b, x, z, 3)
        assert np.all(norm(new[:, :2]-x[:, 1, :2])+new[:, 2]<=x[:, 1, 2]+1e-6)
        rows.append(np.c_[short, score(z, y), score(new, y)])
    return np.vstack(rows)


if __name__ == "__main__":
    for key in ("WE", "SP"):
        for t in (3, 4, 5):
            s = pairs(key, t)
            print(key, t, len(s), round(100*s.mean(), 2), sum(s>=.8), sum(s<.3))
        for splits in (("S30S2", "PL", "Playoffs"), ("S31S1", "S31S2"), ("gameplay",)):
            a = np.vstack([check(key, split) for split in splits])
            for subset in (a, a[a[:, 0]>0]):
                v = subset[:, 1:]
                print(key, splits, len(v), (100*v.mean(0)).round(3), (v>=.8).sum(0), (v<.3).sum(0))
