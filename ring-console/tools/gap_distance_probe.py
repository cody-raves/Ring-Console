"""Paired gap ablation for travel, holding forecast headings fixed. Private replay."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def features(x):
    p = x[:, 1, :2]
    move = p-x[:, 0, :2]
    radius = norm(p-677.5)/400
    radial = (unit(p-677.5)*unit(move)).sum(1)
    gap = np.clip(1-norm(move)/(x[:, 0, 2]-x[:, 1, 2]), 0, 1)
    base = np.c_[np.ones(len(x)), radius, radius**2, radial, radial*radius]
    extra = np.c_[gap, np.exp(-gap/.04), np.minimum(gap/.25, 1), gap*radial]
    return base, extra


def change(b,x,t):
    h = b[:, t-3:t-1]
    f,g = features(h)
    a,c = features(x)
    target = np.minimum(1, norm(b[:, t-1, :2]-h[:, 1, :2])/(h[:, 1, 2]-b[:, t-1, 2]))
    def fit(d,e):
        penalty = 2*np.eye(d.shape[1])
        penalty[0,0] = 0
        return e@np.linalg.solve(d.T@d+penalty, d.T@target)
    return fit(f,a), fit(np.c_[f,g],np.c_[a,c])



def check(key, t, split):
    rows = []
    for bank, x, y, z, _ in batches(key, t, split):
        base, plus = change(bank, x, t)
        p = x[:, 1, :2]
        move = z[:, :2]-p
        room = x[:, 1, 2]-z[:, 2]
        actual = np.minimum(1, norm(y[:, :2]-p)/(x[:, 1, 2]-y[:, 2]))
        length = np.clip(norm(move)+room*(plus-base), 0, room)
        adjusted = np.c_[p+unit(move)*length[:, None], z[:, 2]]
        assert np.all(norm(adjusted[:, :2]-p)<=room+1e-6)
        rows.append(np.c_[abs(actual-base.clip(0,1)), abs(actual-plus.clip(0,1)),
                          score(z, y), score(adjusted, y)])
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    print("Travel MAE without/with gap, overlap reference/adjusted")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in ("WE", "SP") for s in selection])
            z = a[:, 2:]
            print(t, label, len(a), (100*a.mean(0)).round(3), (z>=.8).sum(0), (z<.3).sum(0))
