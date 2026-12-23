"""Local direction disagreement stress test. Requires private replay harness."""
import numpy as np
from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def damp(bank, x, calls, width):
    p = x[:, 1, :2]
    centers = bank[:, 1, :2]
    headings = unit(bank[:, 2, :2]-centers)
    weights = np.exp(-.5*(norm(p[:, None]-centers)/width)**2)
    coherence = norm(weights@headings)/np.maximum(1e-9, weights.sum(1))
    result = calls.copy()
    result[:, :2] -= np.clip(.5-coherence, 0, .5)[:, None]*(calls[:, :2]-p)
    return result


def check(key, split):
    rows = []
    for bank, x, y in gap_travel_check.cases(key, 3, split):
        if split in ("S31S1", "S31S2", "gameplay"):
            bank = np.vstack(transfer_field.banks(key, split))
            z = combined_field.predict(key, 3, x, split)
            if key == "SP":
                z = side_rank.predict(x, z, split)
        else:
            z = grid_learning_curve.estimate(key, 3, bank, x)
        ref = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
        p = x[:, 1, :2]
        calls = [ref, damp(bank, x, ref, 50), damp(bank, x, ref, 100)]
        for call in calls:
            np.testing.assert_array_equal(ref[:, 2], call[:, 2])
            assert np.all(norm(call[:, :2]-p)+call[:, 2] <= x[:, 1, 2]+1e-6)
        # Diagnostic controls only: substitute one revealed component at a time.
        v, actual = ref[:, :2]-p, y[:, :2]-p
        calls.extend([np.c_[p+unit(v)*norm(actual)[:, None], ref[:, 2]],
                      np.c_[p+unit(actual)*norm(v)[:, None], ref[:, 2]]])
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    print("Reference | 50px | 100px | hindsight distance | hindsight heading")
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    groups = {(k, s): check(k, s) for k in ("WE", "SP") for s in splits}
    for keys in (("WE",), ("SP",), ("WE", "SP")):
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                 ("latest", splits[5:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in keys for s in selection])
            print("/".join(keys), label, len(a), (100*a.mean(0)).round(3),
                  "hits", (a>=.8).sum(0), "severe", (a<.3).sum(0))
