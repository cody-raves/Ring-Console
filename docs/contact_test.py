"""Contact geometry and original/reversed terrain scores on a 1355 grid."""
import numpy as np
import cv2
from itertools import product


def surfaces(mask):
    result = [mask.astype('float32')]
    for radius in (10, 30, 60):
        y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
        disk = (x*x+y*y <= radius**2).astype('float32')
        pad = np.pad(result[0], radius, constant_values=1)
        result.append(cv2.filter2D(pad, -1, disk/disk.sum())[radius:-radius, radius:-radius])
    return np.stack(result, -1).clip(0, 1)


def measure(paths, field):
    a, b, c = (paths[:, j:j+3] for j in range(3))
    move = b[:, :, :2]-a[:, :, :2]
    d = np.linalg.norm(move, axis=2)
    gap = a[:, :, 2]-b[:, :, 2]-d
    valid = (d > 0) & (gap >= -3)
    tight = valid & (gap <= np.maximum(3., .1*(a[:, :, 2]-b[:, :, 2])))
    u = move/np.maximum(d[..., None], 1e-9)
    point = b[:, :, :2]+b[:, :, 2:]*u
    x, y = np.rint(point).astype(int).transpose(2, 0, 1)
    valid &= (x >= 0) & (y >= 0) & (x < 1355) & (y < 1355)
    tight &= valid
    terrain = field[y.clip(0, 1354), x.clip(0, 1354)]
    step = c[:, :, :2]-b[:, :, :2]
    travel = np.linalg.norm(step, axis=2)
    frac = travel/(b[:, :, 2]-c[:, :, 2])
    cosine = (step*u).sum(2)/np.maximum(travel, 1e-9)
    center = frac <= .25
    hard = (frac >= .9) & (cosine >= np.sqrt(.5))
    back = ~center & (cosine < 0)
    assert not (hard & (back | center)).any()
    behavior = np.stack([hard, center, back, ~(hard | center | back)], axis=2)
    return point, gap, tight, terrain, behavior


def scores(openings, candidates, field):
    whole = np.concatenate([np.repeat(openings[:, None], 50, axis=1),
                            candidates], 2).reshape(-1, 5, 3)
    _, _, tight, terrain, behavior = measure(whole, field)
    # Positive favors hard continuation at blocked contacts and centering at open ones.
    sign = behavior[:, :, 0].astype(float)-behavior[:, :, 1]
    signal = tight[:, :, None]*sign[:, :, None]*(2*terrain-1)
    return signal.reshape(-1, 50, 3, 4)


def choose(raw, signals, spec):
    scale, *weights = spec
    return (raw/np.maximum(raw.std(1, keepdims=True), 1e-9) +
            signals[:, :, :, scale]@weights).argmax(1)


def tune(raw, signals, hits, overlaps):
    i = np.arange(len(raw))
    def value(spec):
        j = choose(raw, signals, spec)
        return hits[i, j].sum(), overlaps[i, j].mean(), -sum(map(abs, spec[1:]))
    return max(product(range(4), *([[0., .25, -.25, .75, -.75]]*3)), key=value)
