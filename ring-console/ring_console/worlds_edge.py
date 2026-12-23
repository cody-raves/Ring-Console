"""World's Edge one-step inference from a single observed pair; no match history."""
import base64
import json
import zlib
from functools import lru_cache
from math import atan2, cos, degrees, dist, hypot, isfinite, pi, radians, sin
from pathlib import Path

import numpy as np
from numpy.linalg import norm

from . import trial, vision
from .invalid_zones import load_invalid_zone_layer, make_invalid_zone_mask

MAP_ID = "mp_rr_desertlands_hu"
SIZE = 1355
CENTER = np.array([SIZE / 2, SIZE / 2], dtype=np.float32)
# Feature order: trial.FEATURES. Half the legacy weight on ending coverage.
PAIR_WEIGHTS = (1., 2., 0., 0., 1., .5, 1., .25, 0.)


@lru_cache(maxsize=1)
def map_data():
    layer = load_invalid_zone_layer(MAP_ID)
    scale = SIZE / layer.image_size
    points = [(p["x"] * scale, p["y"] * scale) for p in layer.end_locations]
    mask = make_invalid_zone_mask((SIZE, SIZE), MAP_ID)[0]
    path = Path(__file__).with_name("data") / "worlds_edge_terrain.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["format"] != "obstructions-v1/packbits-big/zlib/base64" or record["size"] != SIZE:
        raise ValueError("Unexpected World's Edge terrain format")
    raw = zlib.decompress(base64.b64decode(record["data"], validate=True))
    if len(raw) != (SIZE * SIZE + 7) // 8:
        raise ValueError("Invalid World's Edge terrain length")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=SIZE * SIZE, bitorder="big")
    return mask, points, bits.reshape(SIZE, SIZE).astype(bool)


def exposure(mask, circle):
    """Count marked pixels in the full disk. A clipped sample is not evidence."""
    x, y, radius = circle
    height, width = mask.shape
    if (radius <= 0 or min(x, y) < radius or
            x + radius >= width or y + radius >= height):
        return None
    y0, y1 = int(y-radius), int(y+radius)+1
    x0, x1 = int(x-radius), int(x+radius)+1
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx-x)**2 + (yy-y)**2 <= radius**2
    if not disk.any():
        return None
    return [int(mask[round(y), round(x)]), float(mask[y0:y1, x0:x1][disk].mean())]


def vector(a, b):
    return b.x - a.x, b.y - a.y


def angle(a, b):
    if min(hypot(*a), hypot(*b)) < 1e-4:
        return None
    return degrees(atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def pull(a, b):
    length = hypot(*vector(a, b))
    room = max(1e-6, a.radius - b.radius)
    return dict(distance=length, gap=room-length,
                strength=min(1., length/room),
                bearing=degrees(atan2(b.x-a.x, a.y-b.y)) % 360 if length > 0.01 else None,
                touching=abs(room-length) <= max(6., 0.025 * a.radius))


def candidates(pair, mask, points, terrain):
    previous, current = pair
    last = pull(previous, current)
    pool = vision.score_candidates(pair, CENTER, mask, True)
    available = [p for p in points if dist(p, current.center) <= current.radius]
    rows, signals, marks = [], [], []
    for item in pool:
        c = item.circle
        count = sum(dist(p, c.center) <= c.radius for p in available)
        travel = pull(current, c)["strength"]
        delta = angle(vector(previous, current), vector(current, c))
        follow = (float(np.cos(np.radians(delta)) * last["strength"] * travel)
                  if delta is not None else 0.)
        signals.append(trial.signals(travel, count, len(available), item.valid_fraction,
                                     item.valid_center, follow, last["touching"],
                                     cos(radians(delta or 0)), item.prior, item.geometry))
        rows.append(dict(source=c.source, circle=[c.x, c.y, c.radius], travel=travel,
                         valid=item.valid_center, area=item.valid_fraction, hits=count))
        marks.append(int(vision.center_in_mask([c.x, c.y], terrain)))
    classic = max(pool, key=lambda item: item.circle.score).circle
    return rows, marks, np.array(signals) @ PAIR_WEIGHTS - .5 * np.asarray(marks), classic


def unit(v):
    return v / norm(v) if norm(v) > 1e-8 else np.zeros(2)


def vote(rows, scores, origin, strength):
    """Resolve equal leaders before greedily picking up to three distinct directions."""
    xy = np.array([row["circle"][:2] for row in rows])
    ranked = np.round(scores, 7)
    leaders = xy[ranked == max(ranked)]
    if len(leaders) > 1:
        return np.unique(leaders.round(2), axis=0).mean(axis=0) - origin

    def distinct(a, b):
        if norm(a - b) <= 1:
            return False
        return min(norm(a), norm(b)) < 1 or unit(a) @ unit(b) < np.cos(np.pi / 4)

    order = sorted(range(len(rows)), key=lambda i: (-ranked[i], rows[i]["travel"]))
    directions = []
    for i in order:
        candidate = xy[i] - origin
        if all(distinct(candidate, other) for other in directions):
            directions.append(candidate)
        if len(directions) == 3:
            break
    return strength * np.mean(directions, axis=0)


def sideways(base, move, room, radius, endings):
    """All vectors relative to the smaller input center. Endings are limited to its disk."""
    def count(pos):
        return int(np.count_nonzero(norm(endings - pos, axis=1) <= radius))

    if norm(move) < 1 or len(endings) < 3:
        return base, False
    x, y = unit(move)
    side = room * np.array([-y, x])
    challenger = max([side, -side], key=lambda p: (count(p), -norm(p - base)))
    support = count(challenger)
    if support >= 3 and support > 2 * max(count(base), count(np.zeros(2))):
        return challenger, True
    return base, False


def mountain_detour(current, rows, marks, origin, radius, endings):
    """Divert a straight path into a ridge and majority support elsewhere."""
    clear = []
    obstructed = False
    for row, marked in zip(rows, marks, strict=True):
        if marked and row["source"] == "continue-pull":
            obstructed = True
        if not marked:
            clear.append(row)
    if not obstructed or not clear:
        return current, False
    best = max(row["hits"] for row in clear)
    covered = np.count_nonzero(norm(endings - current, axis=1) <= radius)
    if best < 3 or best <= len(endings) / 2 or best <= covered:
        return current, False
    centers = np.array([row["circle"][:2] for row in clear if row["hits"] == best])
    return np.unique(centers.round(2), axis=0).mean(axis=0) - origin, True


def contact_pull(previous, current, choice, radius):
    """Two-ring experiment: the narrow edge gives a heading, not a guaranteed destination."""
    origin = np.array(current[:2], dtype=float)
    move = origin - previous[:2]
    room = current[2] - radius
    gap = previous[2] - current[2] - norm(move)
    if abs(gap) > max(6., previous[2] * .025) or norm(move) < 1 or choice @ move <= 0:
        return choice, "vote"

    forward = unit(move)
    if radius > room + 1:  # The large R3 child, not the half-radius later rings.
        return room * forward, "straight"

    radial = origin - CENTER
    perpendicular = np.array([-forward[1], forward[0]])
    offset = perpendicular @ radial
    if abs(offset) < 1:  # No reliable side of the map-center line.
        return choice, "vote"
    distance = room * (.5 + .5 * min(1., norm(radial) / (SIZE / 2)))
    heading = unit(forward + np.sign(offset) * perpendicular)
    return distance * heading, "arc"


def gap_pick(pair, rows, scores, points, marks):
    """Combine the directional vote, terrain detours and incoming edge separation."""
    previous, parent = pair
    last = pull(*pair)
    origin = np.array([parent.x, parent.y])
    move = origin - [previous.x, previous.y]
    strength = last["strength"]
    radius = rows[0]["circle"][2]
    room = parent.radius - radius
    if room <= 0:
        raise ValueError("Next radius must be smaller than the input ring")

    def limit(v):
        return v * min(1., room / max(norm(v), 1e-8))

    radial = origin - CENTER
    bias = min(1., norm(radial) / (SIZE / 2)) - 0.5
    base = limit(vote(rows, scores, origin, strength) + room * bias * unit(radial))
    offsets = np.asarray(points).reshape(-1, 2) - origin
    inside = offsets[norm(offsets, axis=1) <= parent.radius]
    side, used = sideways(base, move, room, radius, inside)
    gap = -(1 - strength) * unit(move) if norm(move) >= 1 else np.zeros(2)
    choice, blocked = mountain_detour(limit(side + room * gap / 2), rows, marks,
                                       origin, radius, inside)
    if blocked:
        step, reason = limit(choice), "detour"
    elif not last["touching"] and norm(move) >= 1:
        if used:
            reach = min(1., .5 + norm(radial) / (SIZE / 2))
            step = room * (reach * unit(side) + gap)
        else:
            step = (base + room * gap) / 2
            clear = (row for row, marked in zip(rows, marks, strict=True) if not marked)
            best = max(clear, key=lambda row: (row["hits"], row["area"]), default=None)
            if best and best["hits"] >= 3:
                step += .75 * (np.array(best["circle"][:2]) - origin)
        step, reason = limit(step), "gap vote"
    else:
        step, reason = contact_pull([previous.x, previous.y, previous.radius],
                                    [parent.x, parent.y, parent.radius], choice, radius)
        if reason == "arc":
            # Increase the turn on short arcs without changing the travel distance.
            reach = .5 + .5 * min(1., norm(radial) / (SIZE / 2))
            dx, dy = step
            cross = move[0] * dy - move[1] * dx
            extra = (pi/4) * (1 / reach - 1) * (1 if cross > 0 else -1)
            step = [dx*cos(extra) - dy*sin(extra), dx*sin(extra) + dy*cos(extra)]
    return (origin + step).tolist() + [radius], reason


def we_r4_pick(pair, gap, rows, marks, mask):
    """Use valid area only when the last bearing is weak."""
    r2, r3 = pair
    strength = pull(r2, r3)["strength"]
    if strength >= 1/3:
        return gap, "gap_v2"

    radius = gap[2]
    room = r3.radius - radius
    if room <= 0:
        raise ValueError("R4 must be smaller than R3")
    # Do not let a flat or disabled layer select an arbitrary candidate.
    clear = (row for row, marked in zip(rows, marks, strict=True) if row["valid"] and not marked)
    best = max(clear, key=lambda row: row["area"], default=None)
    current = exposure(mask, gap)
    if best and current is not None and best["area"] > current[1]:
        x, y, _ = best["circle"]
        scale = room / max(room, dist([r3.x, r3.y], [x, y]))
        return [r3.x + (x-r3.x)*scale, r3.y + (y-r3.y)*scale, radius], "valid_area"
    return gap, "gap_v2"


def we_pull_pick(pair, baseline, reason, mask, terrain):
    """Carry fractional travel, not an absolute pixel gap."""
    previous, parent = pair
    last = pull(previous, parent)
    radius = baseline[2]
    reach = (parent.radius - radius) * last["strength"]
    if parent.number == 3 and reason == "arc":
        # V3 has already picked a side. Only extend a short arc on that bearing.
        dx, dy = baseline[0] - parent.x, baseline[1] - parent.y
        if reach <= hypot(dx, dy):
            return baseline, "baseline"
        rule = "extend_arc"
    elif parent.number == 4 and last["strength"] >= 2/3 and reason != "detour":
        # A strong outward pull can keep going instead of taking another turn.
        dx, dy = vector(previous, parent)
        cx, cy = CENTER
        if dx * (parent.x - cx) + dy * (parent.y - cy) <= 0:
            return baseline, "baseline"
        rule = "outward"
    else:
        return baseline, "baseline"

    length = hypot(dx, dy)
    if length < 1e-6 or reach <= 0:
        return baseline, "baseline"
    step = reach / length
    pick = [parent.x + dx * step, parent.y + dy * step, radius]
    if not vision.center_in_mask(pick, mask) or vision.center_in_mask(pick, terrain):
        return baseline, "baseline"
    return pick, rule


def we_turn_pick(pair, baseline, mask, points, terrain):
    """Steer a separated pull using one peripheral ending on V4's side."""
    previous, parent = pair
    keep = baseline, "baseline"
    last = pull(previous, parent)
    x, y, radius = baseline
    room = parent.radius - radius
    if (parent.number not in (3, 4) or room <= 0 or last["touching"]
            or last["gap"] <= 0 or last["bearing"] is None):
        return keep
    origin = (parent.x, parent.y)
    local = [p for p in points if dist(p, origin) <= parent.radius]
    old = exposure(mask, baseline)
    if old is None or (old[0] and any(dist(p, (x, y)) <= radius for p in local)):
        return keep
    # Ignore points that even a centered call would cover. Don't break ties by list order.
    eligible = [(px-parent.x, py-parent.y) for px, py in local
                if dist((px, py), origin) > radius
                and (px-parent.x)*(x-parent.x) + (py-parent.y)*(y-parent.y) > 0]
    if len(eligible) != 1:
        return keep
    ex, ey = eligible[0]
    dx, dy = vector(previous, parent)
    cross = dx*ey - dy*ex
    length = hypot(ex, ey)
    if abs(cross) / last["distance"] < 1e-4:
        return keep
    # Equal weights on the ending bearing and the perpendicular toward that ending.
    sign = 1 if cross > 0 else -1
    vx = ex / length - sign * dy / last["distance"]
    vy = ey / length + sign * dx / last["distance"]
    scale = room / hypot(vx, vy)
    pick = [parent.x + scale*vx, parent.y + scale*vy, radius]
    new = exposure(mask, pick)
    if (new is None or not new[0] or new[1] <= old[1] or vision.center_in_mask(pick, terrain)
            or hypot(scale*vx - ex, scale*vy - ey) > radius):
        return keep
    return pick, "side_turn"


def predict(pair, side=SIZE):
    """Run on the reference grid, then return one next ring in crop coordinates."""
    if (len(pair) != 2 or pair[0].number not in (1, 2, 3)
            or pair[1].number != pair[0].number + 1 or not isfinite(side) or side <= 0
            or not pair[0].radius > pair[1].radius > 0
            or not all(isfinite(v) for c in pair for v in (c.x, c.y, c.radius))):
        raise ValueError("Expected two consecutive observed rings (R1–R4) with decreasing radii.")
    scale = side / SIZE
    pair = [vision.RingCircle(c.number, c.x / scale, c.y / scale, c.radius / scale) for c in pair]
    previous, parent = pair
    target = parent.number + 1
    mask, points, terrain = map_data()
    rows, marks, scores, classic = candidates(pair, mask, points, terrain)
    gap_pick_v2, reason = gap_pick(pair, rows, scores, points, marks)
    picks = {"Classic": [classic.x, classic.y, classic.radius], "Gap V2": gap_pick_v2}
    chosen, rule = gap_pick_v2, reason
    if target == 4:
        chosen, change = we_r4_pick(pair, chosen, rows, marks, mask)
        if change != "gap_v2":
            rule = change
    if target >= 4:
        chosen, change = we_pull_pick(pair, chosen, reason, mask, terrain)
        if change != "baseline":
            rule = change
        picks["WE V4"] = chosen
        chosen, change = we_turn_pick(pair, chosen, mask, points, terrain)
        if change != "baseline":
            rule = change
        picks["WE V5"] = chosen

    x, y, radius = chosen
    model = "Gap V2" if target == 3 else "WE V5"
    winner = vision.RingCircle(target, float(x * scale), float(y * scale), float(radius * scale),
                               source="prediction:" + model.lower().replace(" ", "-"))
    last = pull(previous, parent)
    gap = max(0., last["gap"])
    margin = abs(last["gap"]) - max(6., .025 * previous.radius)
    contact = "Borderline" if abs(margin) <= 2 else ("Touching" if last["touching"] else "Separated")
    analysis = dict(
        model=model, rule=rule, contact=contact, gapPx=round(gap * scale, 2),
        gapPct=round(100 * gap / previous.radius, 1),
        compared=[dict(name=name, cropX=round(float(cx * scale), 2), cropY=round(float(cy * scale), 2),
                       radius=round(float(r * scale), 2)) for name, (cx, cy, r) in picks.items()],
    )
    return winner, analysis
