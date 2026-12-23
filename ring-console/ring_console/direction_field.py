"""A directional field fitted to older, same-map ring transitions (1355 px panel)."""
import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def unit(x):
    return x / np.maximum(norm(x), 1.e-8)


def bound(x):
    return x / np.maximum(norm(x), 1.)


def kernel(offset, width):
    return np.exp(-.5 * np.sum((offset / width)**2, axis=-1))


def _inputs(data):
    v = np.asarray(data, float)
    if (v.ndim != 3 or v.shape[1:] != (2, 3) or not len(v)
            or not np.isfinite(v).all() or np.any(v[:, 1, 2] <= 0)
            or np.any(v[:, 1, 2] >= v[:, 0, 2])):
        raise ValueError("Expected nonempty pairs of finite, shrinking circles")
    a, b = v[:, 0], v[:, 1]
    p = b[:, :2]
    incoming = (p - a[:, :2]) / (a[:, 2:] - b[:, 2:])
    gap = np.maximum(0., a[:, 2:] - b[:, 2:] - norm(p - a[:, :2])) / b[:, 2:]
    return p, incoming, gap


def vectors(pairs, bank, ratio, target, *, leave_out=False):
    """Stack candidate displacements, including alternative headings and strengths."""
    p, inc, gap = _inputs(pairs)
    q, incoming, _ = _inputs(bank[:, :2])
    room = (1. - ratio) * bank[:, 1, 2:]
    move = bound((bank[:, 2, :2] - q) / room)
    offset = q[None] - p[:, None]
    if leave_out:
        if not np.array_equal(pairs, bank[:, :2]):
            raise ValueError("Exclusion requires matched training pairs")
        np.fill_diagonal(offset[:, :, 0], 1.e5)
    radial = unit(p - 677.5)
    edge = np.clip((norm(p - 677.5) - 270.) / 180., 0., 1.)
    tight = np.exp(-gap / .04)
    direction = unit(inc)
    candidates = [direction, tight*direction, radial, edge*radial]
    widths = {3: (20., 40., 80.), 4: (12., 25., 50.), 5: (12., 25., 50.)}[target]
    lengths = np.sum(offset**2, axis=2)
    shortest = lengths.min(axis=1, keepdims=True)
    tied = lengths == shortest
    closest = (tied @ move) / tied.sum(1, keepdims=True)
    candidates.extend([closest, edge*closest, closest*np.exp(-.5*shortest/widths[0]**2)])
    for width in widths:
        w = kernel(offset, width)
        local = (w @ move) / (.1 + w.sum(1, keepdims=True))
        match = w * kernel(inc[:, None] - incoming, .5)
        flow = (match @ move) / (.1 + match.sum(1, keepdims=True))
        density = (w[..., None] * offset / width).sum(1) / (.1 + w.sum(1, keepdims=True))
        candidates.extend([local, bound(1.5 * local), density, flow])
    return np.stack(candidates, axis=-1)


def fit(bank, ratio, target, penalty=3.):
    """Two coordinates per observation; prior forecasts always leave their own path out."""
    x = vectors(bank[:, :2], bank, ratio, target, leave_out=True)
    x = x.reshape(-1, x.shape[-1])
    step = bound((bank[:, 2, :2]-bank[:, 1, :2]) / (bank[:, 1, 2:] * (1. - ratio)))
    return np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1]), x.T @ step.ravel())


def refine(points, p, room, bank, width, tolerance, gain, target):
    """Historical destinations must agree with both proposed location and travel."""
    dest = bank[:, 2, :2]
    prev = bank[:, 1, :2]
    residual = dest - points[:, None]
    travel = norm(dest - p[:, None]) - norm(dest - prev)
    w = kernel(residual, width) * kernel(travel, tolerance)
    # Earlier destinations stay in approximately the same place. Late pulls
    # fan out, so compare parallel moves as well as stationary destinations.
    if target == 5:
        residual = p[:, None] + (dest - prev) - points[:, None]
    else:
        projected = p[:, None] + unit(dest - p[:, None]) * norm(dest - prev)
        residual = projected - points[:, None]
    delta = (w[..., None] * residual).sum(1) / (.1 + w.sum(1, keepdims=True))
    return p + room * bound((points + gain*delta - p) / room)


def outer_consensus(points, p, room, bank):
    """SP R4: prefer a local median pull if the field agrees within 60 degrees."""
    ref = (points - p) / room
    start = bank[:, 1, :2]
    delta = bound((bank[:, 2, :2] - start) / (.5 * bank[:, 1, 2:]))
    distance2 = np.sum((p[:, None] - start)**2, axis=-1)
    w = np.exp(-.5 * (distance2 - distance2.min(axis=1, keepdims=True)) / 20**2)
    w /= w.sum(axis=1, keepdims=True)
    w = np.column_stack([w, np.full(len(p), .3)])[..., None]
    steps = np.concatenate([np.broadcast_to(delta, (len(p), *delta.shape)), ref[:, None]], axis=1)
    center = (w * steps).sum(axis=1) / w.sum(axis=1)
    for _ in range(8):
        weights = w / np.maximum(.01, norm(steps - center[:, None]))
        center = (weights * steps).sum(axis=1) / weights.sum(axis=1)
    agree = (unit(center)*unit(ref)).sum(axis=1, keepdims=True) >= .5
    return np.where(agree & (norm(p - 677.5) >= 400), p + room * bound(center), points)


def fit_predict(key, target, history, pairs, *, gain=1.5, correction=.9, penalty=6.):
    """Only same-map older games, cropped to (previous, parent, child); no IDs."""
    if key not in ('WE', 'SP') or target not in (3, 4, 5):
        raise ValueError("Unsupported map or round")
    bank = np.asarray(history, dtype=float)
    if bank.ndim != 3 or bank.shape[1:] != (3, 3) or len(bank) < 2:
        raise ValueError("Provide two or more training triples")
    _inputs(bank[:, 1:])
    pairs = np.asarray(pairs, dtype=float)
    p, _, _ = _inputs(pairs)
    ratio = float(np.median(bank[:, 2, 2]/bank[:, 1, 2])) if target == 3 else .5
    radius = pairs[:, 1, 2:] * ratio
    room = pairs[:, 1, 2:] - radius
    weights = fit(bank, ratio, target, penalty)
    base = vectors(pairs, bank, ratio, target) @ weights
    points = p + room * bound(base * gain)
    if correction:
        width = {3: 45 if key == "WE" else 35, 4: 30, 5: 18}[target]
        points = refine(points, p, room, bank, width, {3: 25, 4: 18, 5: 10}[target], correction, target)
    if key == "SP" and target == 4:
        points = outer_consensus(points, p, room, bank)
    return np.column_stack([points, radius])
