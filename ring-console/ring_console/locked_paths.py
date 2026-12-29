"""Locked R3/R4 bridge. Only the visible pair and the ending heat enter a call.

The R2 movement kernels are frozen model parameters, not an in-browser
training set. Later movement and bridge offsets use the V2 inputs directly.
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .locked_inputs import REG, inputs, meters, pixels
from .locked_pair import predict as forward

MODEL = Path(__file__).with_name("data") / "locked_paths.npz"
SAMPLES, PATHS, HALF = 1024, 128, 48


def _norm(v):
    return np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)


class _Model(NamedTuple):
    pole: np.ndarray
    inner: float
    outer: float
    angle: float
    radii: np.ndarray
    history: np.ndarray
    origins: np.ndarray
    steps: np.ndarray


@lru_cache(maxsize=4)
def _model(key, stage):
    config, games, _ = inputs(key)
    pole, pull = config["pullCenter"], config["pull"]
    radii = np.array(config["ringRadiiMeters"], dtype=float)
    end = games[:, :2]
    xy = np.stack((end + games[:, 2:4], end + games[:, 4:6], end), axis=1)
    # Match the reference panel arithmetic, including rounding at reach limits.
    panel = pixels(key, xy)
    history = meters(key, panel)
    if stage == 2:
        with np.load(MODEL, allow_pickle=False) as data:
            coeffs = data[key]
        origins, steps = coeffs[:, :2], coeffs[:, 2:]
    else:
        origins = history[:, 0]
        sizes = radii[2:4] * 1355 / REG[key][0]
        steps = (panel[:, 1] - panel[:, 0]) / (sizes[0] - sizes[1])
        steps /= np.maximum(1., _norm(steps))[:, None]
    return _Model(np.array([pole["x"], pole["y"]]), pull["innerMeters"],
                  pull["outerMeters"], np.deg2rad(pull["angleDegrees"]),
                  radii, history, origins, steps)


@lru_cache(maxsize=1)
def _draws():
    """Expand exactly the 30-bit, scrambled seed-5060 Sobol sequence."""
    with np.load(MODEL, allow_pickle=False) as data:
        table = data["sobol"]
    raw = np.empty((SAMPLES * PATHS, 4), dtype=np.uint32)
    raw[0] = table[0]
    for bit, direction in enumerate(table[1:]):
        stride = 1 << bit
        raw[stride::2*stride] = direction
    np.bitwise_xor.accumulate(raw, axis=0, out=raw)
    return raw.reshape(SAMPLES, PATHS, 4) / (1 << 30)


def _endpoints(native, reach):
    # Midpoints of equal-probability intervals, in the heat map's row-major order.
    cumulative = np.cumsum(native["heat"], dtype=float)
    if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
        raise ValueError("No usable R5 distribution")
    samples = (np.arange(SAMPLES) + .5) * cumulative[-1] / SAMPLES
    indices = np.searchsorted(cumulative, samples)
    y, x = np.unravel_index(indices, native["heat"].shape)
    offset = (np.column_stack((x, y)) - native["n"] // 2) * native["cell"]
    return offset / np.maximum(1., _norm(offset) / reach)[:, None]


def _pull(m, points, ring):
    v = m.pole - points
    strength = np.clip((_norm(v) + m.radii[ring-1] - m.inner) / (m.outer - m.inner), 0., 1.)
    arc = np.pi * (1. - strength) + m.angle * strength
    return np.arctan2(v[..., 1], v[..., 0]), strength, arc


def _expand(m, points, ring, uv):
    angle, strength, arc = _pull(m, points, ring)
    bearing = angle + (uv[..., 0] * 2 - 1) * arc
    distance = (m.radii[ring-1] - m.radii[ring]) * np.sqrt(strength + (1-strength)*uv[..., 1])
    return points + distance[..., None] * np.stack((np.cos(bearing), np.sin(bearing)), axis=-1)


def _reverse(m, center, points, stage, room):
    angle, strength, arc = _pull(m, points, stage)
    v = center - points
    turn = np.abs((np.arctan2(v[..., 1], v[..., 0]) - angle + np.pi) % (2*np.pi) - np.pi)
    fraction = _norm(v) / room
    weight = np.exp(-.5 * (np.maximum(turn - arc, 0.) / .22) ** 2)
    weight *= np.exp(-.5 * (np.maximum(np.sqrt(strength) - fraction, 0.) / .105) ** 2)
    return weight / (arc * np.maximum(.20, 1-strength)), fraction


def _bridges(m, center, stage, native):
    room = m.radii[stage-1] - m.radii[stage]
    reach = m.radii[stage-1] - m.radii[-1]
    ends = _endpoints(native, reach)
    nearest = m.history[np.argsort(_norm(m.history[:, 2] - center))[:160]]
    # Bound peak allocations in the WebAssembly heap. An ending and all its
    # simulated and translated paths are always evaluated in the same block.
    for start in range(0, SAMPLES, 128):
        end = ends[start:start+128]
        uv = _draws()[start:start+128]
        points = _expand(m, center + end[:, None], 4, uv[..., :2])
        if stage == 2:
            points = _expand(m, points, 3, uv[..., 2:])
        weights, length = _reverse(m, center, points, stage, room)
        weights[length > 1. + 1.e-10] = 0.

        # Translate both intermediate centers by the same ending displacement.
        delta = center + end[:, None] - nearest[None, :, 2]
        historical = nearest[None, :, stage-2] + delta
        prior, length = _reverse(m, center, historical, stage, room)
        ok = (length <= 1.) & (_norm(historical - center - end[:, None]) <= reach - room + 1.e-8)
        similarity = np.exp(-.5 * (_norm(delta) / 25.) ** 2)
        prior *= similarity * ok
        prior /= similarity.sum(axis=1, keepdims=True) + 3.

        # Each sampled ending has equal total influence, even with sparse
        # support. An empty bridge gets a feasible straight-line step.
        w = np.column_stack((weights / PATHS, prior))
        steps = (np.concatenate((points, historical), axis=1) - center) / room
        empty = w.sum(axis=1) < 1.e-12
        steps[empty, 0] = end[empty] / reach
        w[empty, 0] = 1.
        w /= w.sum(axis=1, keepdims=True) * SAMPLES
        yield steps[w > 0], w[w > 0]


def _density(m, center):
    """Travel fraction relative to uniform disk area, reflecting both boundaries."""
    edge = _norm(m.origins - m.pole) - _norm(center - m.pole)
    w = np.exp(-.5 * (edge / 80.) ** 2) + 20. / len(edge)
    r = np.linspace(0., 1., 51)
    u = _norm(m.steps)[:, None]

    def kernel(d):
        return np.exp(-.5 * (d / .08) ** 2)

    freq = (w[:, None] * (kernel(u-r) + kernel(u+r) + kernel(2-u-r))).sum(axis=0)
    density = freq / np.maximum(r, .08)
    return r, np.clip(density / np.average(density, weights=r), .2, 5.)


def _district(m, steps, neighbors, distances):
    width = max(20., distances[neighbors[7]] / 2.)
    weights = np.exp(-.5 * (distances[neighbors] / width) ** 2)
    votes = np.zeros(len(steps))
    for i, weight in zip(neighbors, weights):
        dx = steps[:, 0] - m.steps[i, 0]
        dy = steps[:, 1] - m.steps[i, 1]
        votes += weight * np.exp((-.5 / .36**2) * (dx*dx + dy*dy))
    return (votes + 1.) / (1. + .25 * weights.sum())


def _scatter(mass, steps, weights):
    # Deposit each vote bilinearly into the four surrounding grid cells.
    p = np.clip((steps + 1) * HALF, 0., HALF*2)
    base = np.floor(p).astype(int).clip(0, 2*HALF-1)
    f = p - base
    for i in (0, 1):
        for j in (0, 1):
            w = weights * (f[:, 0] if i else 1.-f[:, 0]) * (f[:, 1] if j else 1.-f[:, 1])
            np.add.at(mass, (base[:, 1]+j, base[:, 0]+i), w)


def _best(mass, ratio):
    """Maximize expected disk IoU over reachable centers, using NumPy only."""
    y, x = np.mgrid[-2*HALF:2*HALF+1, -2*HALF:2*HALF+1]
    d = np.minimum(2., np.hypot(x, y) * ratio / HALF)
    area = 2*np.arccos(d/2) - .5*d*np.sqrt(4-d*d)
    utility = area / (2*np.pi - area)
    # Zero-pad both operands to cover the linear convolution, then take
    # its central 97x97 cells (equivalent to fftconvolve(..., "same")).
    size = (300, 300)
    args = dict(s=size, axes=(0, 1))
    spectrum = np.fft.rfft2(utility, **args) * np.fft.rfft2(mass, **args)
    full = np.fft.irfft2(spectrum, **args)
    expected = full[2*HALF:4*HALF+1, 2*HALF:4*HALF+1]
    axis = np.arange(-HALF, HALF+1)
    expected[axis[:, None]**2 + axis**2 > HALF**2] = -1.
    row, col = np.unravel_index(expected.argmax(), mass.shape)
    return (np.array([col, row]) - HALF) / HALF


def predict(key, pair, native):
    """Return one disk on the reference panel for the locked early-round route."""
    previous, parent = pair
    stage = parent.number
    if key not in ("WE", "ED") or stage not in (2, 3) or previous.number != stage - 1:
        raise ValueError("The bridge requires a World's Edge or E-District pair through R2 or R3")
    m = _model(key, stage)
    xy = np.array([parent.x, parent.y], dtype=float)
    center = meters(key, xy)
    radius = parent.radius * (400/650 if stage == 2 else .5)
    room = parent.radius - radius
    density = _density(m, center)
    if key == "ED" or native["heat"] is None:
        distances = _norm(m.origins - center)
        neighbors = np.argsort(distances)[:48]
    if key == "WE":
        direction = (forward(key, pair)[:2] - xy) / room
    if native["heat"] is None:
        # Same frozen historical fallback as the offline bridge on abstention.
        width = max(20., distances[neighbors[7]])
        blocks = [(m.steps[neighbors], np.exp(-.5 * (distances[neighbors] / width) ** 2))]
    else:
        blocks = _bridges(m, center, stage, native)
    mass = np.zeros((2*HALF+1, 2*HALF+1))
    for steps, weights in blocks:
        weights *= np.sqrt(np.interp(_norm(steps), *density))
        if key == "ED":
            weights *= np.sqrt(_district(m, steps, neighbors, distances))
        else:
            weights *= np.exp(.8 * (steps @ direction))
        _scatter(mass, steps, weights)
    total = mass.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Empty bridge distribution")
    step = _best(mass / total, room / radius)
    return [*(xy + room * step).tolist(), float(radius)]
