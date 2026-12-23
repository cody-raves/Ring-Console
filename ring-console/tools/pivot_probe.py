"""Rotate historical pulls around their own measured target or R5. Private replay."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def calls(bank, x, ref, t):
    p = x[:, 1, :2]
    q = bank[:, t-2, :2]
    r = ref[:, :2]-p
    v = unit(bank[:, t-1, :2]-q)
    for anchor in sorted({t-1, 4}):
        end = bank[:, anchor, :2]
        axis = end-q
        aim = end-p[:, None]
        aligned = unit(axis)*unit(aim)
        cos = aligned.sum(2)
        sin = unit(axis)[:, 0]*unit(aim)[:, :, 1]-unit(axis)[:, 1]*unit(aim)[:, :, 0]
        side = np.column_stack([-v[:, 1], v[:, 0]])
        rotated = cos[:, :, None]*v+sin[:, :, None]*side
        room = x[:, 1, 2:]-bank[:, anchor, 2]
        excess = np.maximum(0, norm(aim)-room)
        distance = norm(p[:, None]-q)
        w = np.exp(-.5*((distance/25)**2+((norm(aim)-norm(axis))/10)**2+(excess/8)**2))
        mass = .25+w.sum(1, keepdims=True)
        vote = (w[:, :, None]*rotated).sum(1)/mass
        move = unit(r)+.5*vote
        result = np.where((norm(move)>1e-8)[:, None], unit(move), unit(r))
        yield np.c_[p+norm(r)[:, None]*result, ref[:, 2]]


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
    print("Reference | target pivot | R5 pivot (same for R5)")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in ("WE", "SP") for s in selection])
            z = a[:, 1:]
            print(t, label, len(a), int(a[:, 0].sum()), (100*z.mean(0)).round(3),
                  "hits", (z>=.8).sum(0), "misses", (z<.3).sum(0), flush=True)
