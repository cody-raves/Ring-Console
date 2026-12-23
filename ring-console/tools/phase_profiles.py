"""Select isolated one-step profiles on older replays; no recursive calls."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
    from .potential_probe import field
else:
    from ellipse_probe import batches
    from potential_probe import field

TRAIN = ("S30S2", "PL", "Playoffs")
MAPS = ("WE", "SP")


def options(bank, x, ref, t):
    if t not in (3, 4, 5) or x.shape[1:] != (2, 3):
        raise ValueError("Require two observed circles for R3–R5")
    p = x[:, -1, :2]
    v = ref[:, :2]-p
    yield ref
    for w in (25., 65., 140.):
        g = field(bank, p, t, width=w)
        delta = norm(v)[:, None]*unit(unit(v)+.6*g)
        yield np.c_[p+delta, ref[:, 2]]


def evaluate(k, t, s):
    data = batches(k, t, s)
    rows = []
    for bank, x, y, ref, _ in data:
        calls = list(options(bank, x, ref, t))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, -1, :2])+c[:, 2] <= x[:, -1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


def fit():
    data = {(k,t): np.vstack([evaluate(k,t,s) for s in TRAIN])
            for t in (3,4,5) for k in MAPS}
    profiles = {key: int(a.mean(0).argmax()) for key,a in data.items()}
    common = int(np.vstack(list(data.values())).mean(0).argmax())
    return profiles, common


def guard(a, choice):
    old, new = a[:, 0], a[:, choice]
    return (new.mean() >= old.mean() and sum(new >= .8) >= sum(old >= .8)
            and sum(new < .3) <= sum(old < .3))


if __name__ == "__main__":
    profiles, common = fit()
    print(profiles, "shared R3-5", common)
    for (k,t), choice in profiles.items():
        safe = True
        for group in (("S31S1","S31S2"), ("gameplay",)):
            a = np.vstack([evaluate(k,t,s) for s in group])
            safe &= guard(a, choice)
            print(k,t,"S31" if len(group)==2 else "hand",len(a), " | ".join(
                f"{100*c.mean():.2f}/{sum(c>=.8)}/{sum(c<.3)}"
                for c in a[:, [0, common, choice]].T))
        print(k,t,"review" if safe and choice else "retain",choice if safe else 0)
