"""Browser implementation of the Faxer07 V2 odds model for the locked hybrid.

This module operates on numeric map coordinates only. The ED and WE inputs are
pinned separately. Cells hold probability mass, [y, x], with pitch in metres.
The coarse-to-fine estimator combines a smoothed ending prior, historical
displacements and a simulated likelihood of the measured circle. Float32
accumulators (including their reduction order) matter for quantile sampling.
"""
from functools import lru_cache
from math import ceil, pi

import numpy as np

from .locked_inputs import inputs


# Stage: grid pitch, measurement sigma, ending sigma, diffuse mass, spot radius (m).
_SCALE = {2: (8., 30., 14., 15., 100.),
          3: (4., 16., 10., 35., 50.),
          4: (1.5, 13., 6., 10., 20.)}
_DRAWS = 3000
_DEPTH = 28
_HALF = 48


def _districts(points, pois):
    """Smallest enclosing POI by area, otherwise nearest polygon boundary."""
    best = np.full(len(points), np.inf)
    labels = np.zeros(len(points), int)
    x, y = points.T
    for index, poi in enumerate(pois):
        outline = np.asarray(poi['outline'], float)
        a, b = outline.T
        end = np.roll(outline, -1, axis=0)
        dx, dy = (end - outline).T
        area = abs(a @ dy - b @ dx) / 2
        # Even/odd test, excluding horizontal edges before division.
        vertical = dy != 0
        crossing = (b[vertical] > y[:, None]) != (end[vertical, 1] > y[:, None])
        cut = a[vertical] + dx[vertical] * (y[:, None] - b[vertical]) / dy[vertical]
        inside = np.logical_xor.reduce(crossing & (x[:, None] < cut), axis=1)
        # Squared distance to a projection clipped to the segment. Negative
        # scores give precedence to containing labels over outside labels.
        s, t = x[:, None] - a, y[:, None] - b
        length2 = dx*dx + dy*dy
        u = np.clip((s*dx + t*dy) / np.where(length2, length2, 1.), 0., 1.)
        score = ((s-u*dx)**2 + (t-u*dy)**2).min(axis=1)
        score[inside] = -1 / area
        labels[score < best] = index
        best = np.minimum(best, score)
    return labels


@lru_cache(maxsize=2)
def _history(key):
    config, games, stats = inputs(key)
    pois = config['pois']
    games = np.asarray(games, float)
    labels = _districts(games[:, :2], pois)
    count = np.bincount(labels, minlength=len(pois))
    probabilities = {(r['ring'], r['poi']): r['probability'] for r in stats}
    priors = {}
    for stage in _SCALE:
        target = np.array([probabilities[stage, p['name']] for p in pois], float)
        # Pinned V2 ED/WE maps have actual recordings for every POI.
        if np.any(count == 0) or target.sum() <= 0:
            raise ValueError("Missing locked ending prior.")
        weights = target / target.sum() / (count / len(games))
        priors[stage] = weights[labels].astype(np.float32).astype(float)
    return games.astype(np.float32).astype(float), priors


def _radical_inverse(base):
    i = np.arange(21, 21 + _DRAWS)
    result = np.zeros(len(i))
    place = 1.
    while i.any():
        place /= base
        i, digit = np.divmod(i, base)
        result += digit * place
    return result


def _smooth(tensor, sigma):
    """Separable normal filter. The transverse axis folds at the lower rim."""
    cutoff = ceil(3*sigma)
    k = np.exp(-np.arange(cutoff+1)**2 / (2*sigma*sigma)).astype(np.float32)
    k = (k / (2*k.sum(dtype=float) - k[0])).astype(np.float32).astype(float)
    # Gather contributions from left to right, then top to bottom. Cells
    # outside the other three edges have zero density.
    source = tensor.astype(float)
    tmp = np.zeros_like(tensor)
    for d in range(-cutoff, cutoff+1):
        lo, hi = max(0, -d), min(source.shape[2], source.shape[2]-d)
        tmp[:, :, lo:hi] += source[:, :, lo+d:hi+d] * k[abs(d)]
    source = tmp.astype(float)
    out = np.zeros_like(tensor)
    for row in range(_HALF):
        v = source[:, row:row+1]
        if row < cutoff:
            out[:, :cutoff-row] += v * k[row+1:, None]
        lo, hi = max(0, row-cutoff), min(_HALF, row+cutoff+1)
        out[:, lo:hi] += v * k[np.abs(np.arange(lo, hi)-row), None]
    return out


@lru_cache(maxsize=8)
def _likelihood(key, stage, start):
    """Density volume indexed by distance to pole, lateral and axial offsets."""
    config = inputs(key)[0]
    radii = [0., *config['ringRadiiMeters']]
    pole = config['pullCenter']
    params = config['pull']
    low, high, angle = (params[k] for k in ('innerMeters', 'outerMeters', 'angleDegrees'))
    pitch, sigma = _SCALE[stage][:2]
    stop = min(3, stage)
    nearest = max(0., low - radii[stop] - (radii[stop+1] - radii[start]))
    stride = (high - radii[start-1] - nearest) / (_DEPTH - 1)
    centers = nearest + stride*np.arange(_DEPTH)[:, None]
    centers[centers == 0] = .001

    def bias(dist, ring):
        return np.clip((dist + radii[ring] - low) / (high - low), 0., 1.)

    # The positive real axis points from the proposed child to the pole.
    z = np.zeros((_DEPTH, _DRAWS), complex)
    bases = iter((2, 3, 5, 7, 11, 13))
    for ring in range(start-1, stop-1, -1):
        r = centers - z
        distance = np.abs(r)
        distance[distance == 0] = .001
        pull = bias(distance, ring)
        turn = np.deg2rad((2*_radical_inverse(next(bases))-1) * (180 + (angle-180)*pull))
        length = ((radii[ring]-radii[ring+1]) *
                  np.sqrt(pull + (1-pull)*_radical_inverse(next(bases))))
        z += (r / distance) * length * (np.cos(turn) + 1j*np.sin(turn))
        if ring == stage:
            landing = z.copy()
        if ring == 3:
            deviation = np.abs(z - (radii[3]-radii[5])*bias(centers, 3))

    if start == 5:
        order = np.argsort(deviation, axis=1, kind='stable')
        landing = np.take_along_axis(landing, order, axis=1)
        rank = (np.arange(_DRAWS) + .5) / _DRAWS
        weights = .511 + 1.077*rank**2.065 + 3.504*rank**24.54
    else:
        weights = np.ones(_DRAWS)

    # Deposit bilinear mass at cell centers, folding negative transverse offsets.
    x, y = landing.real/pitch + _HALF-.5, abs(landing.imag)/pitch-.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    valid = (i >= 0) & (i < 2*_HALF-1) & (j < _HALF-1)
    depth, draw = np.nonzero(valid)
    i, j = i[valid], j[valid]
    a, b = (x[valid]-i)[:, None], (y[valid]-j)[:, None]
    mass = (weights[draw, None] * np.hstack((1-a, a, 1-a, a))
            * np.hstack((1-b, 1-b, b, b)))
    tensor = np.zeros((_DEPTH, _HALF, 2*_HALF), np.float32)
    np.add.at(tensor, (depth[:, None], np.maximum(0, j[:, None] + [0, 0, 1, 1]),
                       i[:, None] + [0, 1, 0, 1]), mass)
    tensor = _smooth(tensor, sigma/pitch)
    tensor /= 2 * weights.sum() * pitch**2
    return tensor, pole['x'], pole['y'], nearest, stride, pitch


def _sample(volume, dx, dy, center):
    """Rotate into the local pull frame and trilinearly sample the volume."""
    table, cx, cy, offset, stride, pitch = volume
    u = cx - (center[0] + dx)
    v = cy - (center[1] + dy)
    d = np.hypot(u, v)
    d = np.where(d == 0, 1., d)
    u, v = u/d, v/d
    x = -(dx*u + dy*v)/pitch + _HALF-.5
    y = np.maximum(0., np.abs(dx*v-dy*u)/pitch-.5)
    z = np.clip((d-offset)/stride, 0., _DEPTH-1.001)
    valid = (x >= 0) & (x < 2*_HALF-1) & (y < _HALF-1)
    i = np.clip(np.floor(x).astype(int), 0, 2*_HALF-2)
    j = np.minimum(y.astype(int), _HALF-2)
    k = z.astype(int)
    a, b, c = x-i, y-j, z-k

    def plane(index):
        top = table[index, j, i]*(1-a) + table[index, j, i+1]*a
        bottom = table[index, j+1, i]*(1-a) + table[index, j+1, i+1]*a
        return top*(1-b) + bottom*b

    return np.where(valid, plane(k)*(1-c) + plane(k+1)*c, 0.)


def _bell(x, sigma):
    # Store the one-dimensional factors at the reference precision.
    return np.exp(-.5*(x/sigma)**2).astype(np.float32).astype(float)


def _diffuse(axis, offsets, weights):
    """Wide 100 m Gaussian mixture on a 4x coarser lattice, then interpolate."""
    pitch = axis[1]-axis[0]
    coarse = np.arange(0, len(axis)+3, 4) * pitch + axis[0]
    x, y = offsets.T
    u, v = (_bell(coarse - t[:, None], 100.) for t in (x, y))
    coarse_field = np.zeros((len(coarse),)*2, np.float32)
    for a, b, w in zip(u, v, weights):
        coarse_field += np.outer(b, a) * w
    ids = np.arange(len(axis))/4.
    lo = np.minimum(ids.astype(int), len(coarse)-2)
    frac = ids - lo
    field = coarse_field[:, lo]*(1-frac) + coarse_field[:, lo+1]*frac
    return field[lo]*(1-frac[:, None]) + field[lo+1]*frac[:, None] + 1.e-9


def _overlaps(axis, offsets, window):
    """Sparse (game, row, column) addresses for square Gaussian cutoffs."""
    # Round bounds in grid coordinates: 62.5 m spans a fractional
    # number of R4 cells, and endpoint inclusion affects the odds.
    pitch = axis[1]-axis[0]
    centers = offsets.T[:, :, None]/pitch + len(axis)//2
    lower = np.ceil(centers - window/pitch)
    upper = np.floor(centers + window/pitch)
    indices = np.arange(len(axis))
    cols, rows = (indices >= lower) & (indices <= upper)
    return np.nonzero(rows[:, :, None] & cols[:, None, :])


def _local(key, stage, center, axis, offsets, weights, paths):
    _, sigma, width, _, _ = _SCALE[stage]
    fine, count, votes = np.zeros((3, len(axis), len(axis)), np.float32)
    # Chunk to bound temporary arrays even at high-density locations on R4.
    for begin in range(0, len(offsets), 32):
        batch = offsets[begin:begin+32]
        g, j, i = _overlaps(axis, batch, 3*width)
        values = (_bell(axis[i]-batch[g, 0], width) *
                  _bell(axis[j]-batch[g, 1], width)) / (2*pi*width**2)
        np.add.at(fine, (j, i), weights[g+begin]*values)

        g, j, i = _overlaps(axis, batch, 62.5)
        local = _bell(axis[i]-batch[g, 0], 25.) * _bell(axis[j]-batch[g, 1], 25.)
        dx = axis[i] + paths[g+begin, 0]
        dy = axis[j] + paths[g+begin, 1]
        if stage == 2:
            # The archive starts at R3. Simulate R3 -> R2 for each translated path.
            chance = _sample(_likelihood(key, 2, 3), dx, dy, center)
        else:
            chance = _bell(dx, sigma)*_bell(dy, sigma)/(2*pi*sigma**2)
        np.add.at(count, (j, i), local)
        np.add.at(votes, (j, i), local * chance)
    return fine.astype(float), count.astype(float), votes.astype(float)


def _best_spot(heat, axis, center, radius):
    """Integrate circular windows with row prefix sums. Row-major tie break."""
    n = len(axis)
    k = np.arange(n)
    reach = radius / (axis[1]-axis[0])
    prefix = np.pad(np.cumsum(heat, axis=1, dtype=float), ((0, 0), (1, 0)))
    mass = np.zeros_like(heat, dtype=float)
    for delta in range(-int(reach), int(reach)+1):
        span = int((reach**2 - delta**2)**.5)
        row = slice(max(delta, 0), n+min(delta, 0))
        target = slice(max(-delta, 0), n-max(delta, 0))
        mass[target] += (prefix[row, np.minimum(k+span+1, n)]
                         - prefix[row, np.maximum(k-span, 0)])
    mass[heat == 0] = 0.
    j, i = np.unravel_index(mass.argmax(), mass.shape)
    return [float(center[0]+axis[i]), float(center[1]+axis[j]), float(mass[j, i])]


def predict(key, stage, xy):
    """Return the normalized ending grid and only the top spot used by the hybrid."""
    center = np.asarray(xy, float)
    if (key not in ('ED', 'WE') or stage not in _SCALE or center.shape != (2,)
            or not np.isfinite(center).all()):
        raise ValueError('Expected ED or WE, observed ring 2–4 and a finite center in meters.')
    pitch, sigma, _, gap, spot = _SCALE[stage]
    radii = inputs(key)[0]['ringRadiiMeters']
    reach = radii[stage-1] - radii[4] + .8*sigma
    half = ceil(reach/pitch)+1
    axis = np.arange(-half, half+1)*pitch
    result = dict(n=len(axis), cell=pitch, heat=None, spots=[])
    games, priors = _history(key)
    relative = games[:, :2] - center
    distance = np.hypot(*relative.T)
    if not np.any(distance <= reach+100):
        return result
    far = distance <= reach+250
    broad = _diffuse(axis, relative[far], priors[stage][far])
    dx, dy = np.meshgrid(axis, axis)
    broad[np.hypot(dx, dy) > reach] = 0.
    near = distance <= reach+75
    col = 4 if stage == 4 else 2
    fine, count, votes = _local(key, stage, center, axis, relative[near],
                                priors[stage][near], games[near, col:col+2])
    model = _sample(_likelihood(key, stage, 5), dx, dy, center)
    prior = fine + broad.astype(np.float32).astype(float) * (gap / (broad.sum()*pitch**2))
    posterior = prior * (3*model + votes) / (3+count)
    posterior[broad == 0] = 0.
    total = posterior.sum()
    if total > 0:
        heat = (posterior.astype(np.float32) / total).astype(np.float32)
        result.update(heat=heat, spots=[_best_spot(heat, axis, center, spot)])
    return result
