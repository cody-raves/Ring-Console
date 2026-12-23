"""WE R3: counter unusually long R2 pulls in a local R1 neighborhood."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import support_shadow as ss
else:
    import support_shadow as ss

ladder = ss.bg.ladder


def predict(history, pair, ref):
    if pair.shape[1:] != (2, 3) or history.shape[1:] != (2, 3):
        raise ValueError("Measured R1 and R2 only")
    p = pair[:, 1, :2]
    delta = p - pair[:, 0, :2]
    incoming = unit(delta)
    # Condition on where R1 started, then standardize R2 progress along
    # the measured pull axis. Use normalized travel for varied radii.
    dist = norm(pair[:, None, 0, :2] - history[:, 0, :2])
    w = np.exp(-.5 * (dist / 75)**2)
    mass = w.sum(1)
    w /= np.maximum(1e-10, mass[:, None])
    old = ((history[:, 1, :2] - history[:, 0, :2]) /
           (history[:, 0, 2:] - history[:, 1, 2:]))
    projection = incoming @ old.T
    mean = (w * projection).sum(1)
    sigma = np.sqrt(.15**2 + (w * (projection - mean[:, None])**2).sum(1))
    observed = norm(delta) / (pair[:, 0, 2] - pair[:, 1, 2])
    unusual = (observed - mean) / sigma
    gate = (mass >= 4) & (unusual > 1.5)
    # Counterpull only in the exceptional tail; preserve predicted travel.
    strength = gate * .25 * np.clip(unusual - 1.5, 0, 1)
    move = ref[:, :2] - p
    heading = unit(unit(move) - strength[:, None] * incoming)
    out = ref.copy()
    out[gate, :2] = (p + norm(move)[:, None] * heading)[gate]
    assert np.all(norm(out[:, :2] - p) + out[:, 2] <= pair[:, 1, 2] + 1e-5)
    return out, gate


def evaluate(split):
    rows = []
    for b, pair, y, ref, _ in ladder.phase.batches("WE", 3, split):
        if split == "gameplay":
            a, _ = ss.ds.ct.fresh_local.collect("WE", 3)
            pair, y = a[:, :2], a[:, 2]
            ref = ss.ds.ct.frame_shift.forecast("WE", 3, pair, split)
        if split in ladder.TEST:
            b = np.vstack(ss.bg.transfer_field.banks("WE", "S31S1"))
        new, gate = predict(b[:, :2], pair, ref)
        rows.append(np.c_[score(ref, y), score(new, y), gate])
    return np.vstack(rows)


if __name__ == "__main__":
    first, last, hand = map(evaluate, ladder.TEST)
    public = np.vstack([first, last])
    mixed = np.vstack([*map(evaluate, ("S30S1", *ladder.phase.TRAIN)), public])
    for label, group in (("hand", hand), ("S31", public), ("mixed", mixed)):
        print(label, len(group), "flagged", int(group[:, 2].sum()), *[
            f"{100*v.mean():.3f}/{sum(v >= .8)}/{sum(v < .3)}"
            for v in group[:, :2].T])
