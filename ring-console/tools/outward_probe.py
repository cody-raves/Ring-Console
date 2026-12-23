"""R3 challenger: map-specific angle change then outward-only travel extension."""
import numpy as np

if __package__:
    from . import axes_probe, destination_probe
else:
    import axes_probe, destination_probe
from replay import combined_field, gap_travel_check, grid_learning_curve, side_rank, transfer_field
from replay.recent_heading import norm, unit, score, report


def extend(bank, pairs, calls):
    p = pairs[:, 1, :2]
    v = calls[:, :2]-p
    distance = norm(p[:, None]-bank[:, 1, :2]).min(1)
    outward = (unit(v)*unit(p-677.5)).sum(1)
    weight = (.5*np.clip((norm(p-677.5)-300)/100, 0, 1)
              * np.clip(distance/40, 0, 1)*np.clip(2*outward, 0, 1))
    room = pairs[:, 1, 2:] - calls[:, 2:]
    result = calls.copy()
    result[:, :2] += weight[:, None]*(unit(v)*room-v)
    return result


def adjust(key, bank, pairs, calls):
    if key == "SP":
        return destination_probe.predict(bank, pairs, calls)
    if key != "WE":
        raise ValueError("Unknown map")
    coef = axes_probe.fit(key, bank)[1]
    v = calls[:, :2]-pairs[:, 1, :2]
    turn = np.clip(axes_probe.axes(bank, pairs, calls)@coef, -.35, .35)[:, None]
    result = calls.copy()
    result[:, :2] = pairs[:, 1, :2] + v*np.cos(turn) + axes_probe.perpendicular(v)*np.sin(turn)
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
        g = adjust(key, bank, x, z)
        final = extend(bank, x, g)
        np.testing.assert_array_equal(final[:, 2], z[:, 2])
        if np.any(norm(final[:, :2]-x[:, 1, :2])+final[:, 2] > x[:, 1, 2]+1e-6):
            raise ValueError("Outside R2")
        rows.append(np.column_stack([score(o, y) for o in (z, g, extend(bank, x, z), final)]))
    return np.vstack(rows)


if __name__ == "__main__":
    print("Reference | heading only | travel only | both")
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    groups = {(k, s): check(k, s) for k in ("WE", "SP") for s in splits}
    for keys in (("WE",), ("SP",), ("WE", "SP")):
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                 ("latest", splits[5:6]), ("hand", splits[6:])):
            a = np.vstack([groups[k, s] for k in keys for s in selection])
            report("/".join(keys)+" "+label, a)
            delta = a[:, -1]-a[:, 0]
            samples = np.random.default_rng(427).choice(delta, (5000, len(a)))
            print("paired 95% interval pp", np.percentile(samples.mean(1)*100, [2.5, 97.5]).round(3))
