"""Gap-specific R3 sector model: terrain vs geometry on the same queries."""
from functools import lru_cache
import cv2
import numpy as np
from replay import hybrid, combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe

angles = np.deg2rad(np.arange(0, 360, 15))
rays = np.column_stack([np.cos(angles), np.sin(angles)])


@lru_cache(None)
def fields(key):
    valid, terrain, clearance, distance = hybrid.layers(key)
    return np.stack([cv2.boxFilter(f.astype(np.float32), -1, (41, 41))
                     for f in (valid & ~terrain, np.minimum(clearance/40, 1),
                               np.clip(distance/40, -1, 1))], axis=-1)


def design(key, x):
    p = x[:, 1, :2]
    inc = p-x[:, 0, :2]
    gap = x[:, 0, 2]-x[:, 1, 2]-norm(inc)
    radial = unit(p-677.5) @ rays.T
    alignment = unit(inc) @ rays.T
    edge = (norm(p-677.5)[:, None]-300)/120
    base = np.stack([alignment, radial, radial*edge, alignment**2], axis=-1)
    reach = x[:, 1, 2]*(.39 if key=="WE" else .47)
    loc = p[:, None, None] + rays[None, :, None]*reach[:, None, None, None]*np.array(
        [.5, 1., 1.5, 2.])[None, None, :, None]
    i, j = np.moveaxis(np.rint(loc).astype(int).clip(0, 1354), -1, 0)
    terrain = fields(key)[j, i].reshape(len(x), len(rays), -1)
    return gap>2, np.concatenate([base, terrain], axis=-1)


def weights(logits):
    e = np.exp(logits-logits.max(1, keepdims=True))
    return e/e.sum(1, keepdims=True)


def fit(a, y):
    # Each training row represents a measured gap; no held-out outcomes.
    coef = np.zeros(a.shape[-1])
    eye = 3*np.eye(len(coef))
    for _ in range(10):
        w = weights(a@coef)
        grad = np.einsum("ij,ijk->k", w-y, a)+eye@coef
        centered = (a-w[:, None]@a)*np.sqrt(w[..., None])
        mat = centered.reshape(-1, len(coef))
        step = np.linalg.solve(mat.T@mat+eye, grad)
        coef -= step
        if norm(step)<1e-7:
            break
    return coef


def variants(key, bank, x, z, tight=False):
    use, a = design(key, bank[:, :2])
    test, b = design(key, x)
    if tight:
        use, test = ~use, ~test
    y = weights(12*unit(bank[use, 2, :2]-bank[use, 1, :2]) @ rays.T)
    p = x[:, 1, :2]
    v = z[:, :2]-p
    prior = unit(v) @ rays.T
    calls = [z]
    for n in (4, a.shape[-1]):
        logits = b[:, :, :n]@fit(a[use, :, :n], y)
        for concentration in (0, 3):
            vote = weights(logits+concentration*prior)@rays
            call = z.copy()
            call[test, :2] = (p+unit(vote)*norm(v)[:, None])[test]
            np.testing.assert_allclose(norm(call[:, :2]-p), norm(v), atol=1e-6)
            calls.append(call)
    return test, calls


def check(key, t, split, tight=False):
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
        mask, calls = variants(key, bank, x, z, tight)
        def classes(c):
            cosine = (unit(c[:, :2]-x[:, 1, :2])*unit(x[:, 1, :2]-x[:, 0, :2])).sum(1)
            return np.digitize(cosine, [-.5, .5])
        # Post-reveal diagnostic only: rotate the baseline to the true heading.
        p = x[:, 1, :2]
        oracle = z.copy()
        oracle[:, :2] = p+unit(y[:, :2]-p)*norm(z[:, :2]-p)[:, None]
        cosine = (unit(y[:, :2]-p)*unit(z[:, :2]-p)).sum(1)
        error = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        rows.append(np.column_stack([mask]+[score(c, y) for c in calls]+
                                    [classes(c)==classes(y) for c in calls]+[score(oracle, y), error]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tight", action="store_true")
    tight = parser.parse_args().tight
    groups = {(k, s): check(k, 3, s, tight) for k in ("WE", "SP") for s in splits}
    for keys in (("WE",), ("SP",), ("WE","SP")):
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in keys for s in selection])
            b = a[a[:, 0]>0]
            z = a[:, 1:6]
            print("/".join(keys), label, len(b), "correct", b[:, 6:11].sum(0),
                  "IoU", (100*z.mean(0)).round(3), "hits", (z>=.8).sum(0),
                  "miss", (z<.3).sum(0))
            if label == "S31" and len(keys) == 2:
                print("Perfect subset only", 100*np.where(a[:, 0], 1., a[:, 1]).mean())
                for low, high in ((0, 15), (15, 30), (30, 60), (60, 181)):
                    part = b[(b[:, -1]>=low) & (b[:, -1]<high)]
                    print(low, len(part), "hits", sum(part[:, 1]>=.8), "oracle gain pp",
                          100*(part[:, -2]-part[:, 1]).sum()/len(a))
