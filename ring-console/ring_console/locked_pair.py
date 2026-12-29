"""The locked Hybrid2 pair model. Inputs and output use a 1,355 px map panel.

Only the two visible rings enter inference. The Public S30 kernel stores each
stage separately: [x, y, count, sum(dx/room), sum(dy/room)] per distinct
starting center, plus the set of occupied ending centers for the guard.
"""
import base64
from functools import lru_cache
import json
from math import cos, hypot, pi, sin
from pathlib import Path
import zlib

import cv2
import numpy as np
from numpy.linalg import norm

from . import invalid_zones, vision, worlds_edge as we


SP_R3_RATIO = 105.4 / 198
_ANGLES = np.arange(72) * (np.pi / 36)
_UNIT = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_GRID = np.vstack([_UNIT * r for r in (.35, .65, .85, 1.)])


@lru_cache(maxsize=1)
def _model():
    return json.loads(Path(__file__).with_name("data").joinpath("locked_pair.json").read_bytes())


@lru_cache(maxsize=2)
def _layers(key):
    if key == "WE":
        valid, points, terrain = we.map_data()
    else:
        mid = "mp_rr_tropic_island_mu2"
        layer = invalid_zones.load_invalid_zone_layer(mid)
        scale = we.SIZE / layer.image_size
        points = [(p["x"] * scale, p["y"] * scale) for p in layer.end_locations]
        valid = invalid_zones.make_invalid_zone_mask((we.SIZE, we.SIZE), mid)[0]
        record = _model()["spTerrain"]
        if record["format"] != "obstructions-v1/packbits-big/zlib/base64" or record["size"] != we.SIZE:
            raise ValueError("Unexpected Storm Point terrain format")
        packed = zlib.decompress(base64.b64decode(record["data"], validate=True))
        if len(packed) != (we.SIZE**2 + 7) // 8:
            raise ValueError("Invalid Storm Point terrain length")
        bits = np.unpackbits(np.frombuffer(packed, np.uint8), count=we.SIZE**2)
        terrain = bits.reshape(we.SIZE, we.SIZE).astype(bool)

    def distance(mask):
        return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)

    return valid, points, terrain, distance(~terrain), distance(valid) - distance(~valid)


def _storm_prior(pair, origin, fallback):
    """Pair v1 is the sparse-region fallback. Pair v2 adjusts radius and turn."""
    previous, parent = pair
    valid, points, terrain, _, _ = _layers("SP")
    rows, marks, scores, _ = we.candidates(pair, valid, points, terrain)
    move = origin - [previous.x, previous.y]
    radius = rows[0]["circle"][2]
    room = parent.radius - radius
    strength = min(1., norm(move) / max(1.e-6, previous.radius - parent.radius))

    def limit(v):
        return v * min(1., room / max(norm(v), 1e-8))

    radial = origin - we.CENTER
    bias = min(1., norm(radial) / (we.SIZE / 2)) - .5
    base = limit(we.vote(rows, scores, origin, strength) + room * bias * we.unit(radial))
    offsets = np.asarray(points).reshape(-1, 2) - origin
    inside = offsets[norm(offsets, axis=1) <= parent.radius]
    side, _ = we.sideways(base, move, room, radius, inside)
    gap = -(1 - strength) * we.unit(move) if norm(move) >= 1 else np.zeros(2)
    choice, blocked = we.mountain_detour(limit(side + room * gap / 2), rows, marks,
                                        origin, radius, inside)
    step, reason = limit(choice), "detour"
    if not blocked:
        step, reason = we.contact_pull([previous.x, previous.y, previous.radius],
                                       [parent.x, parent.y, parent.radius], step, radius)
    if fallback:
        return [*(origin + step), radius]

    if parent.number == 2:
        radius = parent.radius * SP_R3_RATIO
        step *= (parent.radius - radius) / room
    elif reason == "arc":
        reach = .5 + .5 * min(1., hypot(*radial) / (we.SIZE / 2))
        dx, dy = step
        cross = move[0] * dy - move[1] * dx
        extra = (pi / 4) * (1 / reach - 1) * (1 if cross > 0 else -1)
        step = [dx*cos(extra) - dy*sin(extra), dx*sin(extra) + dy*cos(extra)]
    return [*(origin + step), radius]


def _unit(v):
    return v / max(1e-9, norm(v))


def predict(key, pair):
    """Return [x, y, radius] for SP R3–5 or the WE R3–4 directional prior."""
    if key not in ("SP", "WE") or len(pair) != 2:
        raise ValueError("Expected two rings on Storm Point or World's Edge")
    # The frozen model passed NumPy doubles into candidate generation: plain
    # Python floats can downcast when mixed with float32 screenshot vectors.
    previous, parent = pair = [vision.RingCircle(c.number, *np.asarray(
        [c.x, c.y, c.radius], dtype=float)) for c in pair]
    target = parent.number + 1
    if (previous.number != parent.number - 1 or target not in (3, 4, 5)
            or (key == "WE" and target == 5)
            or not previous.radius > parent.radius > 0
            or not all(np.isfinite([c.x, c.y, c.radius]).all() for c in pair)):
        raise ValueError("Unsupported pair for the locked model")

    origin = np.array([parent.x, parent.y], dtype=float)
    model = _model()[key]
    kernel = np.asarray(model[str(target)], dtype=float)
    offset = kernel[:, :2] * (we.SIZE / 2048) - origin
    count, motion = kernel[:, 2], kernel[:, 3:]
    distances = norm(offset, axis=1)
    endings = np.asarray(model["endings"]) * (we.SIZE / 2048)
    fallback = distances.min() >= 40 and not np.any(norm(endings - origin, axis=1) <= parent.radius)
    if key == "SP":
        prior = _storm_prior(pair, origin, fallback)
    else:
        c, _ = we.predict(pair)
        prior = [c.x, c.y, c.radius]
    if fallback:
        return list(map(float, prior))

    radius = float(prior[2])
    room = parent.radius - radius
    base = (prior[:2] - origin) / room
    weights = np.exp(-.5 * (distances / 20.)**2)
    mass = float(weights @ count)
    local = base
    if mass >= 1e-12:
        movement = 1.5 * (weights @ motion) / mass
        movement /= max(1., norm(movement))
        local = base + (mass / (.1 + mass)) * (movement - base)

    # R3 favors a nearby destination; R4 a parallel shift; R5 a fan outward.
    width, correction, preferred, high = {
        3: (30, .7, .45, .9), 4: (16, 0., .85, 1.), 5: (16, -.5, 1., 1.6),
    }[target]
    weights = np.exp(-.5 * np.sum((offset / width)**2, axis=1))
    mass = float(weights @ count)
    fraction = mass / (mass + .05)
    step = weights @ (motion + count[:, None] * correction * offset / room) / max(mass, 1e-12)
    step /= max(1 / 1.2, norm(step))
    estimate = (1 - fraction) * base + fraction * step

    x, y = np.rint(origin + _GRID * room).astype(int).T
    if min(x.min(), y.min()) < 0 or max(x.max(), y.max()) >= we.SIZE:
        return [*(origin + room * local).tolist(), radius]

    gap = max(0., we.pull(previous, parent)["gap"]) / parent.radius
    tilt = .06 if gap <= .03 else -.06 if gap > .10 else 0.
    heading = _unit(estimate) + tilt * _unit(origin - [previous.x, previous.y])
    _, _, _, clearance, validity = _layers(key)
    clear = clearance[y, x] / radius
    penalty = np.clip((preferred - clear) / .4, 0, 2) + .6 * np.clip(clear - high, 0., 1.)
    scores = 6 * (_GRID @ heading) - 2 * penalty + .15 * np.clip(validity[y, x] / (.3 * radius), -1, 1)
    weights = np.exp(scores - scores.max())
    terrain = weights @ _GRID / weights.sum()
    terrain /= max(.85, norm(terrain))
    pick = .25 * local + .5 * estimate + .25 * terrain
    xy = origin + room * pick / max(1., norm(pick))
    return [*xy.tolist(), radius]
