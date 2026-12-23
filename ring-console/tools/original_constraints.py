"""World's Edge: rank four raw vector endpoints, never relocate them.

Interpretation of ccamfpsApex's Endzone & Ring Prediction (2022). The guide
doesn't prescribe numerical weights. Use hard priorities then equal votes.
"""
import numpy as np
from replay import hybrid


def _land(points, radius):
    valid, mountains, _, _ = hybrid.layers("WE")
    h, w = valid.shape

    def playable(p):
        i, j = np.moveaxis(np.rint(p).astype(int), -1, 0)
        inside = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        i, j = i.clip(0, w - 1), j.clip(0, h - 1)
        return inside & valid[j, i] & ~mountains[j, i]

    # Equal-area annuli approximate playable share around the proposed ending.
    rays = hybrid.UNIT[::3]
    offsets = (np.sqrt((np.arange(4) + .5) / 4)[:, None, None] * rays).reshape(-1, 2)
    disk = points[:, :, None] + radius[:, None, None, None] * offsets
    return playable(points), playable(disk).mean(axis=-1) > .5


def choose(x, points, bank=None):
    """Return indices in [primary +, primary -, alternate +, alternate -].

    x: (n,2,3) measured R1/R2, points: (n,4,2), both on the 1355 panel.
    Optional bank: (m,5,3) prior paths only; caller excludes evaluation games.
    """
    x, points = np.asarray(x, float), np.asarray(points, float)
    if x.shape != (len(x), 2, 3) or points.shape != (len(x), 4, 2):
        raise ValueError("Expected R1/R2 and four endpoints per game")
    first, second = x[:, 0, :2], x[:, 1, :2]
    r1, r2 = x[:, 0, 2], x[:, 1, 2]
    pull = second - first
    move = points - second[:, None]
    travel = np.linalg.norm(move, axis=-1)
    inside = (travel <= r2[:, None] + 1e-6) & (
        np.linalg.norm(points - first[:, None], axis=-1) <= r1[:, None] + 1e-6)
    # Guide diameters: R5 100 m vs R2 650 m. No measured future radii.
    radius = r2 * (100 / 650)
    land, majority = _land(points, radius)

    # Two pixels allow for measurement rounding. A hard inward pull favors
    # subtraction; other contacts favor continuation. Gaps favor shorter moves.
    contact = np.abs(r1 - r2 - np.linalg.norm(pull, axis=-1)) <= 2
    inward = np.linalg.norm(second - 677.5, axis=-1) < np.linalg.norm(first - 677.5, axis=-1)
    counter = contact & inward
    add = np.array([True, False, True, False])
    preferred_sign = add != counter[:, None]
    votes = preferred_sign.astype(int)
    forward = (move * pull[:, None]).sum(axis=-1)
    votes += np.where(contact[:, None], np.where(counter[:, None], forward < 0, forward > 0),
                      travel <= travel.min(axis=1, keepdims=True) + 1e-6)

    if bank is not None:
        history = np.asarray(bank, float)
        if history.shape != (len(history), 5, 3):
            raise ValueError("Expected prior R1–R5 paths")
        # One vote for the densest neighborhood of historical R5 centers.
        count = np.zeros_like(votes)
        for start in range(0, len(history), 256):
            centers = history[start:start + 256, 4, :2]
            distance = np.linalg.norm(points[:, :, None] - centers, axis=-1)
            count += (distance <= radius[:, None, None]).sum(axis=-1)
        votes += count == count.max(axis=1, keepdims=True)

    # Prefer containment, playable endpoint, majority playable disk, then
    # votes. Break ties by expected sign, shorter vector, then input order.
    keys = (travel, ~preferred_sign, -votes, ~majority, ~land, ~inside)
    return np.lexsort(keys, axis=1)[:, 0]
