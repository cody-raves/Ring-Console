"""WE R3: contrast measured approaches with their radial mirror."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import support_shadow as ss
else:
    import support_shadow as ss


def predict(bank, pair, ref):
    if pair.shape[1:] != (2, 3):
        raise ValueError("Measured R1 and R2 only")
    p = pair[:, 1, :2]
    radial = p - 677.5
    axis = unit(radial)
    incoming = p - pair[:, 0, :2]
    mirror = 2 * axis * (axis * incoming).sum(1, keepdims=True) - incoming
    q = bank[:, 1, :2]
    past = q - bank[:, 0, :2]
    local = np.exp(-.5 * (norm(p[:, None] - q) / 60)**2)
    moves = unit(bank[:, 2, :2] - q)
    # Compare conditional headings against an identical spatial prior.
    prior = (local @ moves) / (1 + local.sum(1, keepdims=True))

    def contrast(v):
        w = local * np.exp(-.5 * (norm(v[:, None] - past) / 85)**2)
        mass = w.sum(1, keepdims=True)
        return (w @ moves - mass * prior) / (2 + mass)

    diff = contrast(incoming) - contrast(mirror)
    diff[norm(radial) < 1] = 0
    move = ref[:, :2] - p
    heading = unit(unit(move) + .25 * diff)
    out = np.c_[p + norm(move)[:, None] * heading, ref[:, 2]]
    assert np.all(norm(out[:, :2] - p) + out[:, 2] <= pair[:, 1, 2] + 1e-5)
    return out


def evaluate(split):
    rows = []
    for bank, pair, y, ref, _ in ss.bg.ladder.phase.batches("WE", 3, split):
        if split == "gameplay":
            a, _ = ss.ds.ct.fresh_local.collect("WE", 3)
            pair, y = a[:, :2], a[:, 2]
            ref = ss.ds.ct.frame_shift.forecast("WE", 3, pair, split)
        new = predict(bank, pair, ref)
        rows.append(np.c_[score(ref, y), score(new, y)])
    return np.vstack(rows)


if __name__ == "__main__":
    ladder = ss.bg.ladder
    first, last, hand = map(evaluate, ladder.TEST)
    public = np.vstack([first, last])
    mixed = np.vstack([*map(evaluate, ("S30S1", *ladder.phase.TRAIN)), public])
    for label, group in (("hand", hand), ("S31", public), ("mixed", mixed)):
        print(label, len(group), *[
            f"{100*v.mean():.3f}/{sum(v >= .8)}/{sum(v < .3)}" for v in group.T])
