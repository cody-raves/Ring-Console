"""Forward R3 calibration: learn continuous turns on previous replay errors."""
import numpy as np
from replay import forward_data, resolution_check, hybrid, side_rank, transfer_field
from ring_console import terrain_route
from scipy.optimize import minimize
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
    from . import outward_probe as op
else:
    import profile_ladder as ladder
    import outward_probe as op


def design(x, z):
    p = x[:, 1, :2]
    u = unit(z[:, :2]-p)
    side = np.c_[-u[:, 1], u[:, 0]]
    travel = norm(z[:, :2]-p)/(x[:, 1, 2]-z[:, 2])
    gap = 1-norm(p-x[:, 0, :2])/(x[:, 0, 2]-x[:, 1, 2])
    columns = []
    for v in (p-677.5, p-x[:, 0, :2], x[:, 0, :2]-677.5):
        lateral = (unit(v)*side).sum(1)
        along = (unit(v)*u).sum(1)
        columns.extend([lateral, lateral*along, lateral*gap, lateral*(1-travel),
                        lateral*(norm(p-677.5)/300-1)])
    return np.column_stack(columns)


def fit(features, v, actual, weights):
    # Smoothed equal-radius overlap for training only, exact IoU for scoring.
    along = (v*actual).sum(1)
    cross = v[:, 0]*actual[:, 1]-v[:, 1]*actual[:, 0]
    lengths = norm(v)**2+norm(actual)**2

    def objective(beta):
        a = features@beta
        c, s = np.cos(a), np.sin(a)
        d = np.sqrt(lengths-2*(along*c+cross*s)+.02**2)
        r = np.clip(d/2, 0, 1)
        h = np.sqrt(1-r*r)
        area = np.arccos(r)-r*h
        loss = -(weights@(area/(np.pi-area)))+2*(beta@beta)
        slope = weights*np.pi*h/(np.pi-area)**2*(along*s-cross*c)/d
        return loss, features.T@slope+4*beta

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    assert result.success, result.message
    return result.x


def matched(k, history, x, n_extra):
    _, z, _ = resolution_check.predict(k, 3, history, x, .2 if k=="WE" else .4)
    if k=="SP":
        layers = terrain_route.layers(hybrid.layers(k)[2], None)
        model = terrain_route.fit(history[:, :3], layers, 100)
        z = terrain_route.rotate(x, z, layers, model)
        z = side_rank.rotate(history, x, z)
    bank = np.vstack([history[n_extra:], history[:n_extra]])
    return op.extend(bank, x, op.adjust(k, bank, x, z))


def calibration(k, s):
    public, extra = transfer_field.banks(k, s)
    hist = np.vstack([extra, public])
    z = np.empty_like(hist[:, 2])
    for i in range(5):
        hold = np.arange(len(hist))%5 == i
        z[hold] = matched(k, hist[~hold], hist[hold, :2], sum(~hold[:len(extra)]))
    p = hist[:, 1, :2]
    return [("archive", design(hist[:, :2], z), (z[:, :2]-p)/z[:, 2:],
             (hist[:, 2, :2]-p)/z[:, 2:])]


def rotate(x, z, beta):
    p = x[:, 1, :2]
    v = z[:, :2]-p
    angle = np.clip(design(x, z)@beta, -np.pi/3, np.pi/3)[:, None]
    step = v*np.cos(angle)+v[:, ::-1]*[-1, 1]*np.sin(angle)
    np.testing.assert_allclose(norm(step), norm(v), atol=1e-6)
    return np.c_[p+step, z[:, 2]]


def run(k, same=False):
    prior, results = [], {}
    for s in ("S30S1", "S30S2", "PL", "Playoffs", *ladder.TEST):
        if same and s not in ladder.TEST:
            continue
        x, y, z = [np.vstack(a) for a in zip(*[(pair, target, ref)
                   for _, pair, target, ref, _ in ladder.phase.batches(k, 3, s)])]
        p = x[:, 1, :2]
        v = z[:, :2]-p
        f = design(x, z)
        if same:
            public, extra = transfer_field.banks(k, s)
            np.testing.assert_allclose(matched(k, np.vstack([extra, public]), x, len(extra)), z)
            prior = calibration(k, s)
        calls = [z]
        for recent in ((False,) if same else (False, True)):
            eligible = [row for row in prior if not (s=="Playoffs" and row[0]=="PL")]
            if not eligible:
                calls.append(z)
                continue
            newest = next((row[0] for row in reversed(eligible) if row[0].startswith("S")), None)
            a, b, c, w = [np.concatenate(col) for col in zip(*[
                (a, b, c, np.full(len(a), 2. if recent and name==newest else 1.))
                for name, a, b, c in eligible])]
            beta = fit(a, b, c, w/w.mean())
            calls.append(rotate(x, z, beta))
        results[s] = np.column_stack([score(call, y) for call in calls])
        if same or s=="gameplay":
            continue
        paths, _, _, aliases = forward_data._snapshot(k)
        allowed = {path[:3].tobytes() for path, tags in zip(paths, aliases) if tags=={s}}
        keep = np.array([np.vstack([pair, actual]).tobytes() in allowed for pair, actual in zip(x, y)])
        assert keep.any()
        prior.append((s, f[keep], (v/z[:, 2:])[keep], ((y[:, :2]-p)/z[:, 2:])[keep]))
    return results


if __name__ == "__main__":
    for key in ladder.phase.MAPS:
        same = run(key, True)
        for name, rows in [("matched S31", np.vstack([same["S31S1"], same["S31S2"]])),
                           ("matched hand", same["gameplay"])]:
            print(key, name, *[ladder.summary(col) for col in rows.T], flush=True)
        data = run(key)
        for name, rows in [("archive", np.vstack(list(data.values())[:-1])),
                           ("S31", np.vstack([data["S31S1"], data["S31S2"]])),
                           *data.items()]:
            print(key, name, *[ladder.summary(col) for col in rows.T], flush=True)
