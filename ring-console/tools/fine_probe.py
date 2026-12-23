"""Small R3 rotations from local circular regression on tight historical pairs."""
import numpy as np
from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def tight(x):
    return x[:, 0, 2]-x[:, 1, 2]-norm(x[:, 1, :2]-x[:, 0, :2]) <= 2


def perp(v):
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def dot(a, b):
    return (a*b).sum(-1)


def variants(bank, x, z):
    b = bank[tight(bank)]
    p = x[:, 1, :2]
    v = z[:, :2]-p
    d = unit(v)
    q = b[:, 1, :2]
    hist = unit(b[:, 2, :2]-q)
    incoming = unit(p-x[:, 0, :2])
    old = unit(q-b[:, 0, :2])
    turns = [np.deg2rad(10)*dot(perp(d), incoming)]
    for width in (40, 90):
        offset = (q-p[:, None])/width
        diff = old-incoming[:, None]
        # Predict local heading at zero displacement and approach difference.
        a = np.concatenate([np.ones((*offset.shape[:2], 1)), offset, diff/.4], axis=2)
        w = np.exp(-.5*(dot(offset, offset)+dot(diff, diff)/.7**2))
        w *= np.maximum(0, dot(hist, d[:, None]))
        atw = (a*w[..., None]).transpose(0, 2, 1)
        ridge = np.diag([1., 2., 2., 2., 2.])
        fit = np.linalg.solve(atw@a+ridge, atw@hist)[:, 0]
        turns.append(np.arctan2(dot(perp(d), fit), 1+dot(d, fit)))
    turns.append(np.where(turns[1]*turns[2]>0, (turns[1]+turns[2])/2, 0.))
    calls = [z]
    mask = tight(x)
    for angle in turns:
        r = np.clip(angle, -np.pi/18, np.pi/18)[:, None]
        c = z.copy()
        c[mask, :2] = (p+v*np.cos(r)+perp(v)*np.sin(r))[mask]
        np.testing.assert_allclose(norm(c[:, :2]-p), norm(v), atol=1e-7)
        calls.append(c)
    return calls

def check(key, split):
    t = 3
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
        calls = variants(bank, x, z)
        p = x[:, 1, :2]
        error = np.degrees(np.arccos(dot(unit(z[:, :2]-p), unit(y[:, :2]-p)).clip(-1, 1)))
        rows.append(np.column_stack([np.where(tight(x), error, -1)]+[score(c, y) for c in calls]))
    return np.vstack(rows)


def report(name, a):
    z = a[:, 1:]
    hits = z>=.8
    print(name, len(z), (100*z.mean(0)).round(3), "gain", (hits & ~hits[:, :1]).sum(0),
          "loss", (~hits & hits[:, :1]).sum(0), "severe", (z<.3).sum(0))


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    groups = {(k, s): check(k, s) for k in ("WE", "SP") for s in splits}
    for keys in (("WE",), ("SP",), ("WE","SP")):
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in keys for s in selection])
            report("/".join(keys)+" "+label, a)
            if label=="S31" and len(keys)==2:
                for low, high in ((0, 15), (15, 30), (30, 181)):
                    report(str(low), a[(a[:, 0]>=low) & (a[:, 0]<high)])
