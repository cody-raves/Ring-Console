"""Test a correction from observed approach relative to a radial grid assumption."""
import numpy as np
from replay import grid_learning_curve, gap_travel_check, combined_field, transfer_field, side_rank
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def features(x, z):
    p = x[:, 1, :2]
    v = p-x[:, 0, :2]
    gap = x[:, 0, 2]-x[:, 1, 2]-norm(v)
    tight = np.exp(-np.maximum(0, gap-1.5)/5)
    u = unit(v)
    radial = unit(p-677.5)
    ref = unit(z[:, :2]-p)
    edge = (norm(p-677.5)-300)/150
    directions = np.stack([u-radial, u-ref, radial-ref, ref], 2)
    weights = np.column_stack([tight, 1-tight, tight*edge, (1-tight)*edge])
    return (directions[..., None]*weights[:, None, None]).reshape(len(x), 2, -1)


def fit(key, t, bank):
    terms, labels = [], []
    for i in range(5):
        held = np.arange(len(bank))%5 == i
        x, y = bank[held, t-3:t-1], bank[held, t-1]
        z = grid_learning_curve.estimate(key, t, bank[~held], x)
        terms.append(features(x, z))
        labels.append((y[:, :2]-z[:, :2])/(x[:, 1, 2:]-z[:, 2:]))
    a = np.vstack(terms).reshape(-1, 16)
    return np.linalg.solve(a.T@a+20*np.eye(16), a.T@np.vstack(labels).ravel())


def adjust(x, z, coef, gain, angle_only):
    p = x[:, 1, :2]
    room = x[:, 1, 2:]-z[:, 2:]
    v = (z[:, :2]-p)/room
    w = v+gain*(features(x, z)@coef)
    length = norm(v) if angle_only else norm(w)
    call = np.column_stack([p+room*unit(w)*np.minimum(1, length[:, None]), z[:, 2]])
    if not np.isfinite(call).all() or np.any(norm(call[:, :2]-p)>room.ravel()+1e-6):
        raise ValueError("Invalid correction")
    return call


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
        if t == 3:
            z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        coef = fit(key, t, bank)
        calls = [z]+[adjust(x, z, coef, g, a) for a in (False, True) for g in (.5, 1.)]
        gap = x[:, 0, 2]-x[:, 1, 2]-norm(x[:, 1, :2]-x[:, 0, :2])
        calls.extend(np.where((gap>2)[:, None], c, z) for c in calls[1:])
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    for t in (3, 4, 5):
        splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for keys in (("WE",), ("SP",), ("WE","SP")):
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
                a = np.vstack([groups[k, s] for k in keys for s in selection])
                print(t, "/".join(keys), label, (100*a.mean(0)).round(2),
                      (a>=.8).sum(0), (a<.3).sum(0), flush=True)
