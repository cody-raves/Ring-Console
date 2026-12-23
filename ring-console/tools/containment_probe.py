"""Test R5 containment as a constraint, separating forecast from post-reveal diagnostics."""
import numpy as np
from replay import combined_field, forward_data, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def project(x, z, end):
    """Pull a call just far enough to contain a candidate R5, then bound by parent."""
    p = x[:, 1, :2]
    d = z[:, None, :2]-end[..., :2]
    room = z[:, None, 2]-end[..., 2]
    child = end[..., :2]+unit(d)*np.minimum(norm(d), room)[..., None]
    delta = child-p[:, None]
    return p[:, None]+unit(delta)*np.minimum(norm(delta), (x[:, 1, 2]-z[:, 2])[:, None])[..., None]


def predict(bank, t, x, z):
    p = x[:, 1, :2]
    end = bank[None, :, 4]
    q = bank[None, :, t-2, :2]
    prior = bank[None, :, t-3, :2]
    room = x[:, None, 1, 2]-end[..., 2]
    stretch = norm(end[..., :2]-p[:, None])-norm(end[..., :2]-q)
    distance = norm(q-p[:, None])
    turn = norm(unit(q-prior)-unit(p-x[:, 0, :2])[:, None])
    legal = norm(end[..., :2]-p[:, None])<=room
    width = 60 if t==3 else 40
    w = legal*np.exp(-.5*((stretch/30)**2+(distance/width)**2+(turn/.8)**2))
    candidates = project(x, z, end)
    delta = candidates-z[:, None, :2]
    support = w.sum(1)
    mean = (delta*w[..., None]).sum(1)/(.5+support[:, None])
    best = w.argmax(1)
    top = delta[np.arange(len(x)), best]
    calls = [z]
    for shift in (mean, top*(w.max(1)>.3)[:, None]):
        c = z.copy()
        c[:, :2] += shift
        if np.any(norm(c[:, :2]-p)+c[:, 2]>x[:, 1, 2]+1e-6):
            raise ValueError("Unnested")
        calls.append(c)
    return calls


def check(key, t, split):
    rows = []
    if split == "S30S1":
        paths = forward_data.cases(key, "S30S2", t)[0]
    elif split != "gameplay":
        ids = forward_data.cases(key, split, t)[-1]
        full, names, _ = forward_data.full(key)
        paths = full[[names.index(name) for name in ids]]
    for i, (bank, x, y) in enumerate(gap_travel_check.cases(key, t, split)):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, t, x, split)
            if key == "SP" and t == 3:
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, t, bank, x)
        if t == 3:
            z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        calls = predict(bank, t, x, z)
        if __package__:
            from . import containment_rank
        else:
            import containment_rank
        calls.append(containment_rank.ranked(key, bank, t, x, z))
        if split != "gameplay":
            # Diagnostics only. Never used for selecting candidates.
            truth = paths[i:i+len(x)]
            np.testing.assert_array_equal(truth[:, t-1], y)
            end = truth[:, 4]
            p = x[:, 1, :2]
            diagnostic = project(x, z, end[:, None])[:, 0]
            fraction = (x[:, 1, 2]-z[:, 2])/(x[:, 1, 2]-end[:, 2])
            direct = p+fraction[:, None]*(end[:, :2]-p)
            calls.extend(np.column_stack([q, z[:, 2]]) for q in (direct, diagnostic))
            # Diagnostic: nearest candidate after reveal, including unchanged.
            row, loc, _ = containment_rank.options(bank, t, x, z)
            oracle = z.copy()
            for j in np.unique(row):
                menu = np.vstack([z[j, :2], loc[row==j]])
                oracle[j, :2] = menu[norm(menu-y[j, :2]).argmin()]
            calls.append(oracle)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for keys in (("WE",), ("SP",), ("WE","SP")):
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
                a = np.vstack([groups[k, s] for k in keys for s in selection])
                print(t, "/".join(keys), label, (100*a.mean(0)).round(3),
                      (a>=.8).sum(0), (a<.3).sum(0), flush=True)
