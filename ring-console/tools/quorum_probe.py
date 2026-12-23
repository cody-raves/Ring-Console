"""Compare matched one-vote and cross-split quorum calls. Private harness required."""
from functools import lru_cache
import numpy as np
from replay import combined_field, forward_data, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


@lru_cache(None)
def provenance(key):
    paths, _, splits = forward_data.full(key)
    return {b.tobytes(): s for b, s in zip(paths, splits, strict=True)}


def dot(a, b):
    return (a*b).sum(-1)


def vote(key, t, bank, x, z, destination=False):
    p = x[:, 1, :2]
    inc = (p-x[:, 0, :2])/(x[:, 0, 2:]-x[:, 1, 2:])
    q = bank[:, t-2, :2]
    old = (q-bank[:, t-3, :2])/(bank[:, t-3, 2:]-bank[:, t-2, 2:])
    width = {3: 60, 4: 40, 5: 30}[t]
    cost = (norm(p[:, None]-q)/width)**2 + (norm(inc[:, None]-old)/.8)**2
    idx = np.argsort(cost, axis=1, kind="stable")[:, :5]
    close = np.take_along_axis(cost, idx, axis=1) <= 4
    ray = unit(bank[:, t-1, :2]-q)[idx]
    if destination:
        offset = bank[idx, t-1, :2]-p[:, None]
        ray = unit(offset)
        close &= (norm(offset)>0) & (norm(offset)<=x[:, 1, 2:]-z[:, 2:]+2)
    sources = np.array([provenance(key)[b.tobytes()] for b in bank])[idx]
    agree = ((ray@ray.transpose(0, 2, 1)) >= np.cos(np.deg2rad(25))) & close[:, None]
    # Anchor on the most supported heading, breaking ties by input distance.
    anchor = np.where(close, agree.sum(2), -1).argmax(1)
    mask = agree[np.arange(len(x)), anchor]
    group = unit((ray*mask[..., None]).sum(1))
    enough = mask.sum(1)>=3
    separate = enough & ((sources!=sources[np.arange(len(x)), anchor, None]) & mask).any(1)
    length = norm(z[:, :2]-p)
    calls = [z]
    nearest = ray[np.arange(len(x)), close.argmax(1)]
    for use, heading in ((enough, nearest), (enough, group),
                         (separate, nearest), (separate, group)):
        c = z.copy()
        c[use, :2] = p[use]+heading[use]*length[use, None]
        np.testing.assert_allclose(norm(c[:, :2]-p), length, atol=1e-6)
        calls.append(c)
    return enough, separate, calls


def check(key, t, split, destination=False):
    rows = []
    for bank, x, y in gap_travel_check.cases(key, t, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, t, x, split)
            if key=="SP" and t==3:
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, t, bank, x)
        if t==3:
            z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        enough, separate, calls = vote(key, t, bank, x, z, destination)
        rows.append(np.column_stack([enough, separate]+[score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", action="store_true")
    destination = parser.parse_args().destination
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s, destination) for k in ("WE", "SP") for s in splits}
        for keys in (("WE",), ("SP",), ("WE","SP")):
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
                a = np.vstack([groups[k, s] for k in keys for s in selection])
                z = a[:, 2:]
                print(t, "/".join(keys), label, a[:, :2].sum(0), (100*z.mean(0)).round(3),
                      (z>=.8).sum(0), (z<.3).sum(0), flush=True)
                if len(keys)==2 and label=="S31":
                    for group in (a[:, 1]>0, a[:, 1]==0):
                        print("reference", group.sum(), round(100*z[group, 0].mean(), 2),
                              (z[group, 0]>=.8).sum(), (z[group, 0]<.3).sum())
