"""Experimental travel-only correction on measured R3/R4 and a contained R5 guess."""
from math import dist, isfinite


def adjust(key, pair, guess):
    """All inputs are (x, y, radius); no absolute map scale or reveal required."""
    if key not in ("WE", "SP") or len(pair) != 2:
        raise ValueError("Expected WE or SP and a measured R3/R4 pair")
    outer, parent = pair
    if (any(len(c) != 3 or not all(map(isfinite, c)) for c in (outer, parent, guess))
            or not outer[2] > parent[2] > guess[2] > 0):
        raise ValueError("Expected finite, shrinking circles")
    room = parent[2] - guess[2]
    length = dist(parent[:2], guess[:2])
    if length > room + 1e-7:
        raise ValueError("Expected a contained R5 forecast")
    if not length:
        return list(guess)
    gap = 1 - dist(outer[:2], parent[:2]) / (outer[2] - parent[2])
    away = min(1., max(0., gap / .15))
    if key == "SP":
        travel = length * (1 - .25 * away)
    else:
        travel = length + .35 * (1 - away) * (room - length)
    xy = [parent[i] + (guess[i] - parent[i]) * (travel / length) for i in (0, 1)]
    return [*xy, guess[2]]
