"""Test local quadratic vs linear heading adjustment. Private replay."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def calls(bank, x, ref, t):
    p = x[:, 1, :2]
    q = bank[:, t-2, :2]
    v = unit(bank[:, t-1, :2]-q)
    r = ref[:, :2]-p
    for width in (50., 100.):
        dx, dy = ((q-p[:, None])/width).transpose(2, 0, 1)
        weights = np.exp(-.5*(dx**2+dy**2))
        design = np.stack([np.ones_like(dx), dx, dy, dx**2, dy**2, dx*dy], axis=2)
        def fit(n):
            features = design[:, :, :n]
            wx = (weights[:, :, None]*features).transpose(0, 2, 1)
            return np.linalg.solve(wx@features+np.eye(n), wx@v)[:, 0]
        move = unit(r)+.5*(fit(6)-fit(3))
        heading = np.where((norm(move)>1e-8)[:, None], unit(move), unit(r))
        yield np.c_[p+norm(r)[:, None]*heading, ref[:, 2]]


def check(key, t, split):
    rows = []
    for bank, x, y, ref, flag in batches(key, t, split):
        options = [ref, *calls(bank, x, ref, t)]
        for c in options:
            np.testing.assert_allclose(norm(c[:, :2]-x[:, 1, :2]), norm(ref[:, :2]-x[:, 1, :2]))
            np.testing.assert_array_equal(c[:, 2], ref[:, 2])
        rows.append(np.column_stack([flag, *[score(c, y) for c in options]]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    print("Reference | 50px | 100px")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in ("WE", "SP") for s in selection])
            z = a[:, 1:]
            print("clear", (100*z[a[:, 0]==0].mean(0)).round(3))
            print(t, label, len(a), int(a[:, 0].sum()), (100*z.mean(0)).round(3),
                  "hits", (z>=.8).sum(0), "misses", (z<.3).sum(0), flush=True)
