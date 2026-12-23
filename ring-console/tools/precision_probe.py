"""Input precision stress test. Requires private replay harness."""
from unittest.mock import patch
import numpy as np
from replay import (combined_field, direction_blind,
                    side_rank, transfer_check, transfer_field, we_atlas)
from replay.recent_heading import score, norm
from ring_console import vision
if __package__:
    from . import outward_probe
else:
    import outward_probe



HUD = {"WE": [398., 195., 120., 60.], "SP": [409.5, 198., 105.5, 52.5]}


def run(key, t, split):
    cases = transfer_check.inputs(key, t, split)
    raw = np.asarray([p for _, p, _ in cases], dtype=float)
    y = np.asarray([a for _, _, a in cases])
    radius = raw.copy()
    radius[:, :, 2] = HUD[key][t-3:t-1]
    center = raw.copy()
    center[:, :, :2] = np.round(center[:, :, :2])
    both = center.copy()
    both[:, :, 2] = radius[:, :, 2]
    x = np.concatenate([raw, radius, center, both])
    z = combined_field.predict(key, t, x, split)
    if t == 3:
        if key == "SP":
            z = side_rank.predict(x, z, split)
        bank = np.vstack(transfer_field.banks(key, split))
        z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
    with patch.object(vision, "playable_fraction", we_atlas.disk_fraction):
        base = np.array([direction_blind.default(key, [vision.RingCircle(i, *c)
                         for i, c in enumerate(pair, t-2)]) for pair in x])
    calls = np.stack([base, z]).reshape(2, 4, len(y), 3)
    drift = norm(calls[..., :2]-calls[:, :1, :, :2])/y[:, 2]
    values = np.asarray([[score(c, y) for c in model] for model in calls])
    return np.stack([values, drift])


if __name__ == "__main__":
    print("Raw / HUD radii / integer centers / both")
    for t in (3, 4, 5):
        for source, splits in [("S31", ["S31S1", "S31S2"]), ("hand", ["gameplay"])]:
            rows = [np.concatenate([run(k, t, s) for s in splits], axis=-1) for k in ("WE", "SP")]
            for k, data in zip(("WE", "SP", "both"), rows+[np.concatenate(rows, axis=-1)]):
                for name, scores, shifts in zip(("default", "research"), *data):
                    print(t, source, k, name, scores.shape[-1], (100*scores.mean(1)).round(3),
                          "hits", (scores>=.8).sum(1), "severe", (scores<.3).sum(1),
                          "jumps", (shifts>.25).sum(1), flush=True)
