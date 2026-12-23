"""Learn expected overlap gain from an R5 containment edit on historical folds."""
import numpy as np
from replay import grid_learning_curve
from replay.recent_heading import norm, unit
if __package__:
    from . import containment_probe as cp
else:
    import containment_probe as cp


def options(bank, t, x, z):
    p = x[:, 1, :2]
    end = bank[None, :, 4]
    q = bank[None, :, t-2, :2]
    d = bank[None, :, t-1, :2]
    old = q-bank[None, :, t-3, :2]
    inc = p-x[:, 0, :2]
    room = x[:, None, 1, 2]-end[..., 2]
    legal = norm(end[..., :2]-p[:, None]) <= room
    row, col = np.nonzero(legal)
    loc = cp.project(x, z, end)[row, col]
    length = z[row, 2]
    step = loc-p[row]
    ref = z[row, :2]-p[row]
    delta = loc-z[row, :2]
    origin = q[0, col]
    dest = d[0, col]
    finish = end[0, col, :2]
    def cos(a, b):
        return (unit(a)*unit(b)).sum(-1)
    terms = [norm(delta)/length, norm(step)/length, norm(ref)/length,
             cos(step, ref), cos(step, inc[row]), cos(step, p[row]-677.5),
             cos(step, dest-origin), cos(inc[row], old[0, col]),
             norm(finish-p[row])/room[row, 0], norm(origin-p[row])/length,
             norm(dest-loc)/length, norm(dest-z[row, :2])/length,
             (norm(finish-p[row])-norm(finish-origin))/length,
             norm(p[row]-677.5)/400,
             norm(inc[row])/(x[row, 0, 2]-x[row, 1, 2])]
    a = np.stack(terms, axis=1)
    shift = np.minimum(1, 4*a[:, :1])
    changes = a[:, 4:7]-np.stack(
        [cos(ref, inc[row]), cos(ref, p[row]-677.5), cos(ref, dest-origin)], axis=1)
    approach_contrast = cos(inc[row], old[0, col])-cos(ref, old[0, col])
    design = np.column_stack([np.ones(len(a)), a, a*a, changes, approach_contrast])
    return row, loc, shift*design


def fit(key, t, bank):
    aa, yy = [], []
    for fold in range(5):
        hold = np.arange(len(bank))%5 == fold
        x = bank[hold, t-3:t-1]
        y = bank[hold, t-1]
        z = grid_learning_curve.estimate(key, t, bank[~hold], x)
        row, loc, a = options(bank[~hold], t, x, z)
        def approx(p):
            u = (norm(p-y[row, :2])/(2*y[row, 2])).clip(0, 1)
            f = np.arccos(u)-u*np.sqrt(1-u*u)
            return f/(np.pi-f)
        w = np.sqrt(10/np.maximum(10, np.bincount(row)[row]))
        aa.append(a*w[:, None])
        yy.append(w*(approx(loc)-approx(z[row, :2])))
    a = np.vstack(aa)
    return np.linalg.solve(a.T@a+4*np.eye(a.shape[1]), a.T@np.concatenate(yy))


def ranked(key, bank, t, x, z):
    row, loc, design = options(bank, t, x, z)
    gain = design@fit(key, t, bank)
    c = z.copy()
    for i in np.unique(row):
        idx = np.flatnonzero(row==i)
        best = idx[gain[idx].argmax()]
        if gain[best]>.03:
            c[i, :2] = loc[best]
    return c
