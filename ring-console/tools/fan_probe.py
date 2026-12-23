"""Offline R3: vote on bearings of intersections of forward historical rays."""
import numpy as np

from replay import combined_field, side_rank, transfer_check, transfer_field
from replay.recent_heading import norm, score, unit


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def vote(pair, bank, scale, turn):
    p = pair[1, :2]
    origins = bank[:, 1, :2]
    incoming = unit(origins - bank[:, 0, :2])
    cost = (norm(origins-p)/scale)**2 + (norm(incoming-unit(p-pair[0, :2]))/turn)**2
    idx = cost.argsort()[:24]
    a = origins[idx]
    u = unit(bank[idx, 2, :2] - a)
    i, j = np.triu_indices(len(idx), 1)
    det = cross(u[i], u[j])
    i, j, det = (v[abs(det) > .2] for v in (i, j, det))
    t = cross(a[j]-a[i], u[j])/det
    s = cross(a[j]-a[i], u[i])/det
    bearing = a[i] + t[:, None]*u[i] - p
    radius = pair[1, 2]
    valid = (t > 0) & (s > 0) & (np.maximum(t, s) < radius) & (norm(bearing) < radius)
    w = valid*abs(det)*np.exp(-.5*(cost[idx[i]]+cost[idx[j]]))
    return w @ unit(bearing) / (w.sum()+.25)


def check(key, split):
    rows = transfer_check.inputs(key, 3, split)
    x = np.array([r[1] for r in rows], float)
    y = np.array([r[2] for r in rows], float)
    bank = np.vstack(transfer_field.banks(key, split))
    ref = combined_field.predict(key, 3, x, split)
    if key == "SP":
        ref = side_rank.predict(x, ref, split)
    p = x[:, 1, :2]
    v = ref[:, :2]-p
    scores = [score(ref, y)]
    for scale, turn in [(50, .65), (90, 1.2), (60, 100)]:
        fan = np.array([vote(pair, bank, scale, turn) for pair in x])
        for strength in (.25, 1.):
            z = ref.copy()
            z[:, :2] = p + norm(v)[:, None]*unit(unit(v)+strength*fan)
            scores.append(score(z, y))
    return np.array(scores).T


def report(name, scores):
    delta = scores[:, 1:] - scores[:, :1]
    print(name, len(scores), 'base %', round(100*scores[:, 0].mean(), 3),
          'delta pp', (100*delta.mean(0)).round(3), flush=True)


if __name__ == "__main__":
    print('Each pair: 0.25 / 1.0 strength; narrow, broad, position only')
    for key in ('WE', 'SP'):
        pooled = []
        for split in ('S31S1', 'S31S2', 'gameplay'):
            scores = check(key, split)
            report(key+' '+split, scores)
            if split != 'gameplay':
                pooled.append(scores)
        report(key+' S31', np.vstack(pooled))
