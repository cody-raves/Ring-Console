"""WE R4: transport local historical moves in a map-radial frame."""
import numpy as np
from replay import transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder, fresh_local, frame_shift
else:
    import profile_ladder as ladder, fresh_local, frame_shift


def left(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def variants(bank, x, ref):
    p = x[:, 1, :2]
    q = bank[:, 2, :2]
    v = unit(bank[:, 3, :2] - q)
    radial = unit(q - 677.5)
    frame = np.column_stack(((v * radial).sum(1), (v * left(radial)).sum(1)))
    base = ref[:, :2] - p
    axis = unit(p - 677.5)
    dist = norm(p[:, None] - q)
    yield ref
    for width in (60., 120., 220.):
        w = np.exp(-.5 * (dist / width)**2)
        w /= w.sum(1, keepdims=True) + 1.
        local = w @ frame
        transported = local[:, :1]*axis + local[:, 1:]*left(axis)
        for correction in (transported - w @ v, transported):
            for gain in (.25, .75):
                direction = unit(unit(base) + gain * correction)
                yield np.c_[p + norm(base)[:, None]*direction, ref[:, 2]]


def batches(split):
    if split == "gameplay":
        triples, _ = fresh_local.collect("WE", 4)
        x = triples[:, :2]
        bank = np.vstack(transfer_field.banks("WE", split))
        yield bank, x, triples[:, 2], frame_shift.forecast("WE", 4, x, split)
        return
    for bank, x, y, ref, _ in ladder.phase.batches("WE", 4, split):
        control = list(ladder.phase.options(bank, x, ref, 4))[ladder.INDEX["WE", 4]]
        yield bank, x, y, control


def evaluate(split):
    rows = []
    for bank, x, y, ref in batches(split):
        calls = list(variants(bank, x, ref))
        for z in calls:
            assert np.all(norm(z[:, :2] - x[:, 1, :2]) + z[:, 2] <= x[:, 1, 2] + 1e-5)
        rows.append(np.column_stack([score(z, y) for z in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    dev = np.vstack([evaluate(s) for s in ladder.phase.TRAIN])
    choice = 1 + int(dev[:, 1:].mean(0).argmax())
    print("dev", choice, (100*dev.mean(0)).round(4))
    first, second, hand = map(evaluate, ladder.TEST)
    s31 = np.vstack([first, second])
    mixed = np.vstack([evaluate("S30S1"), dev, s31])
    for name, a in (("hand", hand), ("S31", s31), ("mixed", mixed)):
        print(name, ladder.summary(a[:, 0]), ladder.summary(a[:, choice]), ladder.phase.guard(a, choice))
