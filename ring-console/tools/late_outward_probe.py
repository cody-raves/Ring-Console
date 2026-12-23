"""Replay frozen outward-only travel on measured R2/R3 and R3/R4 pairs."""
import numpy as np

if __package__:
    from .outward_probe import extend
else:
    from outward_probe import extend
from replay import combined_field, gap_travel_check, grid_learning_curve, transfer_field
from replay.recent_heading import norm, report, score


def check(key, target, split):
    rows = []
    for bank, pairs, actual in gap_travel_check.cases(key, target, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            calls = combined_field.predict(key, target, pairs, split)
        else:
            calls = grid_learning_curve.estimate(key, target, bank, pairs)
        # extend looks up index 1, i.e. target-2 in the full history.
        candidate = extend(bank[:, target-3:target-1], pairs, calls)
        np.testing.assert_array_equal(candidate[:, 2], calls[:, 2])
        if not np.all(norm(candidate[:, :2]-pairs[:, 1, :2]) + candidate[:, 2]
                      <= pairs[:, 1, 2] + 1e-6):
            raise ValueError(f"Outside R{target-1}")
        rows.append(np.c_[score(calls, actual), score(candidate, actual)])
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    print("Reference | outward only")
    for target in (4, 5):
        groups = {(k, s): check(k, target, s) for k in ("WE", "SP") for s in splits}
        for keys in (("WE",), ("SP",), ("WE", "SP")):
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                     ("gameplay", splits[6:])):
                a = np.vstack([groups[k, s] for k in keys for s in selection])
                report(f"R{target} {'/'.join(keys)} {label}", a)
                delta = (a[:, 1]-a[:, 0])*100
                samples = np.random.default_rng(427).choice(delta, (5000, len(a)))
                interval = np.percentile(samples.mean(1), [2.5, 97.5])
                print(f"delta pp {delta.mean():+.3f}, paired 95% interval", interval.round(3))
