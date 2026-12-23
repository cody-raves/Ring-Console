"""One-step lateral error carry. Requires private replay harness."""
import numpy as np
from replay import transfer_check, forward_data
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def adjust(x, z, prior):
    p = x[:, 1, :2]
    incoming = p-x[:, 0, :2]
    a = unit(incoming)
    err = (p-prior)/(x[:, 0, 2:]-x[:, 1, 2:])
    axial = a*(err*a).sum(1, keepdims=True)
    reach = x[:, 1, 2:]-z[:, 2:]
    move = (z[:, :2]-p)/reach + .25*(err-axial)
    return np.c_[p+reach*move/np.maximum(1., norm(move)[:, None]), z[:, 2]]


def ids(key, t, split):
    if split == "gameplay":
        return [row[0] for row in transfer_check.inputs(key, t, split)]
    return forward_data.cases(key, split, t)[3]


def run(key, split):
    previous = {}
    rows = []
    for t in (3, 4, 5):
        (bank, x, y, z, _), = batches(key, t, split)
        names = ids(key, t, split)
        p = x[:, 1, :2]
        start = x[:, 0, :2]
        if t == 3:
            w = np.exp(-.5*(norm(start[:, None]-bank[:, 0, :2])/100)**2)
            moves = (bank[:, 1, :2]-bank[:, 0, :2])/(bank[:, 0, 2:]-bank[:, 1, 2:])
            prior = start+(x[:, 0, 2:]-x[:, 1, 2:])*(w@moves)/(.25+w.sum(1, keepdims=True))
        else:
            prior = np.array([previous[name] for name in names])
        new = adjust(x, z, prior)
        previous = dict(zip(names, z[:, :2], strict=True))
        assert len(previous)==len(z)
        assert np.all(norm(new[:, :2]-p)+new[:, 2]<=x[:, 1, 2]+1e-6)
        u = unit(p-start)
        progress = ((p-prior)*u).sum(1)/(x[:, 0, 2]-x[:, 1, 2])
        warning = ((norm(p-start)>.85*(x[:, 0, 2]-x[:, 1, 2])) & (progress>.2)
                   & ((unit(prior-start)*u).sum(1)>.8))
        counter = ((y[:, :2]-p)*u).sum(1)<0
        rows.append(np.c_[score(z,y), score(new,y), warning, warning & counter])
    return rows


if __name__ == "__main__":
    for key in ("WE", "SP"):
        for splits in (("S30S2","PL","Playoffs"), ("S31S1","S31S2"), ("gameplay",)):
            for t, parts in enumerate(zip(*(run(key,s) for s in splits)), 3):
                data = np.vstack(parts)
                a = data[:, :2]
                print(key, splits[0], t, len(a), (100*a.mean(0)).round(3), (a>=.8).sum(0),
                      (a<.3).sum(0), "warnings/reversals", data[:, 2:].sum(0))
