"""Separate candidate coverage from real neighborhood reweighting. Private replay."""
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
    d = norm(p[:, None]-q)

    def turn(u):
        heading = np.where((norm(u)>1e-8)[:, None], unit(u), unit(r))
        return np.c_[p+norm(r)[:, None]*heading, ref[:, 2]]

    # Match conflict_probe's tied nearest heading.
    near = (d == d.min(1, keepdims=True)) @ v
    other = np.where(near@v.T < 0, d, np.inf)
    alt = (np.isfinite(other) & (other == other.min(1, keepdims=True))) @ v
    yield turn(near)
    yield turn(alt)

    # Each historical pull gets support only from other historical pulls.
    w = 30.
    a = np.exp(-.5*(norm(q[:, None]-q)/w)**2)
    np.fill_diagonal(a, 0.)
    support = ((a@v)*v).sum(1)/(.25+a.sum(1))
    weights = np.exp(-.5*(d/w)**2)

    def avg(h):
        return h@v/(.2+h.sum(1, keepdims=True))

    yield turn(unit(r)+avg(weights*(1+support))-avg(weights))


def check(key, t, split):
    rows = []
    for bank, x, y, ref, flag in batches(key, t, split):
        options = [ref, *calls(bank, x, ref, t)]
        for c in options:
            np.testing.assert_allclose(norm(c[:, :2]-x[:, 1, :2]), norm(ref[:, :2]-x[:, 1, :2]))
            np.testing.assert_array_equal(c[:, 2], ref[:, 2])
        base, near, alt, real = [score(c, y) for c in options]
        # Hindsight only: the best available direction, no changes on clear cases.
        best = np.where(flag, np.maximum.reduce([base, near, alt]), base)
        rows.append(np.column_stack([flag, base, best, real]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    print("Reference | hindsight on flagged only | neighbor support")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in ("WE", "SP") for s in selection])
            z = a[:, 1:]
            print(t, label, len(a), int(a[:, 0].sum()), (100*z.mean(0)).round(3),
                  "hits", (z>=.8).sum(0), "misses", (z<.3).sum(0), flush=True)
