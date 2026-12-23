"""Select isolated one-step profiles on older replays; no recursive calls."""
import numpy as np
from replay import forward_data, transfer_field, transfer_check
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
    from .potential_probe import field
else:
    from ellipse_probe import batches
    from potential_probe import field

TRAIN = ("S30S2", "PL", "Playoffs")
MAPS = ("WE", "SP")


def early(key, split):
    if split == "gameplay":
        pairs = np.asarray([x for _, x, _ in transfer_check.inputs(key, 3, split)])
    else:
        bank, pairs, _, _ = forward_data.cases(key, split, 3)
    if split not in TRAIN:
        bank = np.vstack(transfer_field.banks(key, split))
    parent = pairs[:, 0]
    radius = parent[:, 2:] * np.median(bank[:, 1, 2]/bank[:, 0, 2])
    return bank, parent[:, None], pairs[:, 1], np.c_[parent[:, :2], radius], None


def options(bank, x, ref, t):
    p = x[:, -1, :2]
    room = x[:, -1, 2:]-ref[:, 2:]
    q = bank[:, t-2, :2]
    moves = bank[:, t-1, :2]-q
    v = ref[:, :2]-p
    yield ref
    for w in (25., 65., 140.):
        d = norm(p[:, None]-q)**2
        weights = np.exp(-.5*(d-d.min(1, keepdims=True))/w**2)
        weights /= weights.sum(1, keepdims=True)
        if t == 2:
            delta = weights@(moves/(bank[:, 0, 2:]-bank[:, 1, 2:]))
            delta = room*delta/np.maximum(1., norm(delta)[:, None])
        else:
            g = field(bank, p, t, width=w)
            delta = norm(v)[:, None]*unit(unit(v)+.6*g)
        yield np.c_[p+delta, ref[:, 2]]


def evaluate(k, t, s):
    data = [early(k, s)] if t == 2 else batches(k, t, s)
    rows = []
    for bank, x, y, ref, _ in data:
        calls = list(options(bank, x, ref, t))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, -1, :2])+c[:, 2] <= x[:, -1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


def fit():
    data = {(k,t): np.vstack([evaluate(k,t,s) for s in TRAIN])
            for t in (3,4,5,2) for k in MAPS}
    profiles = {key: int(a.mean(0).argmax()) for key,a in data.items()}
    common = int(np.vstack([a for (_,t),a in data.items() if t != 2]).mean(0).argmax())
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
                for c in a[:, [0, common if t != 2 else 0, choice]].T))
        print(k,t,"review" if safe and choice else "retain",choice if safe else 0)
