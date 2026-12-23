"""Near reversal corrections. Requires private replay harness."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def calls(x, ref):
    p = x[:, 1, :2]
    incoming = p-x[:, 0, :2]
    v = ref[:, :2]-p
    reverse = -unit(incoming)
    agreement = (unit(v)*reverse).sum(1)
    gap = 1-norm(incoming)/(x[:, 0, 2]-x[:, 1, 2])
    use = (agreement>=np.cos(np.radians(30))) & (norm(incoming)>3)
    projection = (v*reverse).sum(1, keepdims=True)*reverse
    for condition, move in ((use, norm(v)[:, None]*reverse),
                            (use, projection), (use & (gap>=.25), projection)):
        yield np.where(condition[:, None], np.c_[p+move, ref[:, 2]], ref)


def check(key, t, split):
    rows = []
    for bank, x, y, ref, flag in batches(key, t, split):
        options = [ref, *calls(x, ref)]
        for c in options:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2]<=x[:, 1, 2]+1e-6)
            np.testing.assert_array_equal(c[:, 2], ref[:, 2])
        rows.append(np.column_stack([flag, *[score(c, y) for c in options]]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    print("Reference | align | project | project with gap")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in ("WE", "SP") for s in selection])
            z = a[:, 1:]
            print(t, label, len(a), (abs(z-z[:, :1])>1e-8).sum(0), (100*z.mean(0)).round(3),
                  "hits", (z>=.8).sum(0), "misses", (z<.3).sum(0), flush=True)
