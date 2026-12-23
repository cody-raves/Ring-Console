"""WE R3: learn an origin-to-R1 heading blend from earlier matches only."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import support_shadow as ss
else:
    import support_shadow as ss

ladder = ss.bg.ladder


def geometry(pair):
    if pair.shape[1:] != (2, 3):
        raise ValueError("Measured R1 and R2 only")
    origin = pair[:, 0, :2] - 677.5
    pull = pair[:, 1, :2] - pair[:, 0, :2]
    strength = norm(pull) / (pair[:, 0, 2] - pair[:, 1, 2])
    cosine = (unit(origin) * unit(pull)).sum(1)
    valid = (norm(origin) > 1) & (norm(pull) > 1)
    return unit(origin) * valid[:, None], np.c_[strength, cosine]


def blend(pair, ref, alpha):
    axis, _ = geometry(pair)
    p = pair[:, 1, :2]
    move = ref[:, :2] - p
    direction = unit(unit(move) + alpha[:, None] * axis)
    out = np.c_[p + direction * norm(move)[:, None], ref[:, 2]]
    assert np.all(norm(out[:, :2] - p) + out[:, 2] <= pair[:, 1, 2] + 1e-5)
    return out


def development(split):
    return np.vstack([np.c_[x.reshape(len(x), 6), z, y]
                      for _, x, y, z, _ in ladder.phase.batches("WE", 3, split)])


def crossfit(bank):
    op = ss.bg.op
    rows = []
    for fold in range(5):
        hold = np.arange(len(bank)) % 5 == fold
        b, x = bank[~hold], bank[hold, :2]
        z = op.grid_learning_curve.estimate("WE", 3, b, x)
        ref = op.extend(b, x, op.adjust("WE", b, x, z))
        rows.append(np.c_[x.reshape(len(x), 6), ref, bank[hold, 2]])
    return np.vstack(rows)


def predict(train, pair, ref):
    x, z, truth = train[:, :6].reshape(-1, 2, 3), train[:, 6:9], train[:, 9:]
    # Locally fit a quadratic response to +/- 0.15 heading perturbations.
    step = .15
    low, high = [score(blend(x, z, np.full(len(x), t)), truth) for t in (-step, step)]
    base = score(z, truth)
    d = geometry(pair)[1][:, None] - geometry(x)[1]
    w = np.exp(-.5 * norm(d / [.16, .45])**2)
    slope = w @ (high - low) / (2 * step)
    curvature = w @ (2 * base - high - low) / step**2
    alpha = np.clip(slope / (12 + np.maximum(0, curvature)), -step, step)
    return blend(pair, ref, alpha)


def evaluate(split, train):
    rows = []
    for b, pair, y, ref, _ in ladder.phase.batches("WE", 3, split):
        if split == "gameplay":
            a, _ = ss.ds.ct.fresh_local.collect("WE", 3)
            pair, y = a[:, :2], a[:, 2]
            ref = ss.ds.ct.frame_shift.forecast("WE", 3, pair, split)
        history = crossfit(b) if split not in ladder.TEST else train
        new = predict(history, pair, ref)
        rows.append(np.c_[score(ref, y), score(new, y)])
    return np.vstack(rows)


if __name__ == "__main__":
    train = np.vstack(list(map(development, ladder.phase.TRAIN)))
    first, last, hand = [evaluate(s, train) for s in ladder.TEST]
    public = np.vstack([first, last])
    mixed = np.vstack([*[evaluate(s, None) for s in ("S30S1", *ladder.phase.TRAIN)], public])
    for label, group in (("hand", hand), ("S31", public), ("mixed", mixed)):
        print(label, len(group), *[
            f"{100*v.mean():.3f}/{sum(v >= .8)}/{sum(v < .3)}" for v in group.T])
