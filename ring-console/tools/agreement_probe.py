"""Evaluate R3 heading ambiguity. The oracle column is not a forecast."""
import numpy as np

from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def alternative(bank, x, z):
    p = x[:, 1, :2]
    v = z[:, :2]-p
    q = bank[:, 1, :2]
    u = unit(bank[:, 2, :2]-q)
    d = norm(p[:, None]-q)
    weights = np.exp(-.5*((d/50)**2-(d.min(1, keepdims=True)/50)**2))
    weights /= weights.sum(1, keepdims=True)
    agreement = (unit(v)*(weights@u)).sum(1)
    centers = np.stack([unit(v), -unit(v)], axis=1)
    for _ in range(8):
        labels = np.argmax(centers@u.T, axis=1)
        mass = np.stack([weights*(labels == i) for i in (0, 1)], axis=1)
        nxt = unit(mass@u)
        centers = np.where(norm(nxt)[..., None] < .5, centers, nxt)
    eligible = (agreement < .5) & (mass[:, 1].sum(1) > .1)
    alt = z.copy()
    alt[eligible, :2] = (p + centers[:, 1]*norm(v)[:, None])[eligible]
    return agreement, eligible, alt


def check(key, split):
    rows = []
    for bank, x, actual in gap_travel_check.cases(key, 3, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, 3, x, split)
            if key == "SP":
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, 3, bank, x)
        ref = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        agreement, eligible, alt = alternative(bank, x, ref)
        rows.append(np.column_stack([score(ref, actual), score(alt, actual), agreement, eligible]))
    return np.vstack(rows)


def report(name, data):
    ref, alt, agreement, eligible = data.T
    print(name, len(ref), f"original {ref.mean():.2%} switch {alt.mean():.2%}",
          f"hindsight choice {np.maximum(ref, alt).mean():.2%}",
          f"better {sum(alt > ref)}/{int(eligible.sum())}")
    for label, mask in (("low", agreement < .5), ("high", agreement >= .5)):
        values = ref[mask]
        if len(values):
            print(label, len(values), f"{values.mean():.2%}", "hits", sum(values >= .8),
                  "misses", sum(values < .3))


if __name__ == "__main__":
    groups = []
    for key in ("WE", "SP"):
        data = [check(key, s) for s in ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")]
        groups.append(data)
        for name, part in (("mixed", data[:6]), ("S31", data[4:6]), ("hand", data[6:])):
            report(key+" "+name, np.vstack(part))
    for name, indices in (("mixed", range(6)), ("S31", (4, 5)), ("hand", (6,))):
        report(name, np.vstack([group[i] for group in groups for i in indices]))
