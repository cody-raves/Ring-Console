"""Historical approach tie-break and direction-aligned neighborhoods. Private replay."""
import numpy as np
from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe, conflict_probe
else:
    import outward_probe, conflict_probe



def candidates(bank, x, ref, t):
    p = x[:, 1, :2]
    q = bank[:, t-2, :2]
    v = unit(bank[:, t-1, :2]-q)
    offset = p[:, None]-q
    d = norm(offset)
    r = ref[:, :2]-p

    def turn(move):
        direction = np.where((norm(move)>1e-8)[:, None], unit(move), unit(r))
        return np.c_[p+norm(r)[:, None]*direction, ref[:, 2]]

    nearest = d.argmin(1)
    opposite = np.where(v[nearest]@v.T < 0, d, np.inf).argmin(1)
    approach = p-x[:, 0, :2]
    previous = q-bank[:, t-3, :2]
    close = norm(approach-previous[nearest]) <= norm(approach-previous[opposite])
    yield turn(v[nearest])
    yield turn(v[np.where(close, nearest, opposite)])

    # Compare an ellipse aligned with each historic move to a circular kernel.
    along = (offset*v).sum(2)
    cross = norm(offset-along[..., None]*v)
    for width, ratio in ((25., 2.), (50., .5)):
        def average(dist2):
            weights = np.exp(-.5*dist2/width**2)
            return weights@v/(weights.sum(1, keepdims=True)+.2)
        change = average(cross**2+(along/ratio)**2)-average(d**2)
        yield turn(unit(r)+.5*change)


def batches(key, t, split):
    for bank, x, y in gap_travel_check.cases(key, t, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, t, x, split)
            if key == "SP" and t == 3:
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, t, bank, x)
        ref = z
        if t == 3:
            ref = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        flag = conflict_probe.margin(bank, x, t)<40
        yield bank, x, y, ref, flag


def check(key, t, split):
    rows = []
    for bank, x, y, ref, flag in batches(key, t, split):
        calls = [ref, *candidates(bank, x, ref, t)]
        for c in calls:
            np.testing.assert_allclose(norm(c[:, :2]-x[:, 1, :2]), norm(ref[:, :2]-x[:, 1, :2]))
            np.testing.assert_array_equal(c[:, 2], ref[:, 2])
        rows.append(np.column_stack([flag, *[score(c, y) for c in calls]]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4, 5):
        for k in ("WE", "SP"):
            groups = {s: check(k, t, s) for s in splits}
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                     ("hand", splits[6:])):
                a = np.vstack([groups[s] for s in selection])
                conflict = a[a[:, 0]>0, 1:4]
                scores = a[:, [1, 4, 5]]
                print(k, t, label, "ties", len(conflict),
                      (100*conflict.mean(0)).round(3) if len(conflict) else "-",
                      "all", len(scores), (100*scores.mean(0)).round(3),
                      "hits", (scores>=.8).sum(0), "severe", (scores<.3).sum(0), flush=True)
