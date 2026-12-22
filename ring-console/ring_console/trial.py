"""Optional next-ring ranker. No replay data, match identifiers or target circles."""
from math import dist, hypot

import numpy as np

from .invalid_zones import load_invalid_zone_layer

MAPS = ("mp_rr_desertlands_hu", "mp_rr_tropic_island_mu2")
FEATURES = ("travel", "endings", "area", "valid", "follow", "contact", "turn", "prior", "geometry")
# Freeze the cautious all-match fit for prospective tests. Never auto-promote
# a new search result into the browser or replace the existing default.
TRIAL = (1., 4., 0., 0., 1., 0.5, 1., 0.25, 0.)


def signals(travel, covered, available, area, valid, follow, touching, turn, prior, geometry):
    """All distances are normalized by available center travel, not pixels."""
    return (-travel, covered / (available + 4), area, float(valid), follow,
            travel * touching, travel * (1. - abs(turn)), prior / 2.6, geometry)


def winner(totals, features):
    # Ignore float noise. Prefer smaller moves on a tie, then generation order.
    return max(range(len(totals)), key=lambda i: (round(totals[i], 7), features[i][0]))


def rate(pool, pair, map_id, side):
    """Rate an existing candidate pool using just the last two measured circles."""
    layer = load_invalid_zone_layer(map_id)
    if map_id not in MAPS or layer is None:
        raise ValueError("Trial weights require World's Edge or Storm Point.")
    prev, parent = pair
    scale = side / layer.image_size
    locations = [(p["x"] * scale, p["y"] * scale) for p in layer.end_locations]
    locations = [p for p in locations if dist(p, parent.center) <= parent.radius]
    vx, vy = parent.x - prev.x, parent.y - prev.y
    length = hypot(vx, vy)
    room = max(1e-6, prev.radius - parent.radius)
    strength = min(1., length / room)
    touching = abs(room - length) <= max(6. * side / 1355, 0.025 * prev.radius)
    features = []
    for item in pool:
        c = item.circle
        dx, dy = c.x - parent.x, c.y - parent.y
        step = hypot(dx, dy)
        travel = min(1., step / max(1e-6, parent.radius - c.radius))
        cosine = (vx*dx + vy*dy) / (length*step) if min(length, step) >= 1e-4 else 1.
        covered = sum(dist(p, c.center) <= c.radius for p in locations)
        features.append(signals(travel, covered, len(locations), item.valid_fraction,
                                item.valid_center, cosine*travel*strength, touching, cosine,
                                item.prior, item.geometry))
    totals = (np.array(features) @ TRIAL).tolist()
    for item, total in zip(pool, totals):
        item.circle.score = total
    return winner(totals, features)
