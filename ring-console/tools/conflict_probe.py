"""Historical heading conflict as a pre-reveal warning. Requires private replay."""
import numpy as np
from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def margin(bank, x, t):
    centers = bank[:, t-2, :2]
    moves = unit(bank[:, t-1, :2]-centers)
    d = norm(x[:, None, 1, :2]-centers)
    near = d.min(1)
    # Average tied nearest headings so the result is independent of bank order.
    ref = (d == near[:, None]) @ moves
    opposing = (ref @ moves.T) < 0
    far = np.where(opposing, d, np.inf).min(1)
    return np.where(norm(ref) < 1e-8, 0., far-near)


def check(key, t, split):
    rows = []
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
        gap = margin(bank, x, t)
        p = x[:, 1, :2]
        short = ref.copy()
        short[:, :2] -= .25*np.exp(-.5*(gap[:, None]/40)**2)*(ref[:, :2]-p)
        rows.append(np.column_stack([gap, score(ref, y), score(short, y)]))
    return np.vstack(rows)


def stats(a):
    return (len(a), (100*a.mean(0)).round(2).tolist(), (a>=.8).sum(0).tolist(),
            (a<.3).sum(0).tolist()) if len(a) else (0,)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4, 5):
        for k in ("WE", "SP"):
            groups = {s: check(k, t, s) for s in splits}
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                     ("hand", splits[6:])):
                a = np.vstack([groups[s] for s in selection])
                flag = a[:, 0] < 40
                print(k, t, label, "flag", stats(a[flag, 1:]), "clear", stats(a[~flag, 1:]),
                      "all", stats(a[:, 1:]), flush=True)
