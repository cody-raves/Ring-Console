"""WE R5: test a divergence-free heading component, private replay only."""
import numpy as np
from replay import transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder, fresh_local, frame_shift
else:
    import profile_ladder as ladder, fresh_local, frame_shift


def calls(bank, x, control):
    p = x[:, 1, :2]
    yield control
    # Rotate observed historical R5 moves into the potential frame, then undo
    # the rotation on output. No query R5 measurements enter either field.
    rot = np.array([[0., 1.], [-1., 0.]])
    history = bank.copy()
    q = bank[:, 3, :2]
    history[:, 4, :2] = q + (bank[:, 4, :2] - q) @ rot
    v = control[:, :2] - p
    for width in (25., 50.):
        swirl = ladder.phase.field(history, p, 5, width=width) @ rot.T
        for gain in (.15, .35, .6):
            direction = unit(unit(v) + gain * swirl)
            yield np.c_[p + norm(v)[:, None] * direction, control[:, 2]]


def batches(split):
    if split == "gameplay":
        data, _ = fresh_local.collect("WE", 5)
        x = data[:, :2]
        yield (np.vstack(transfer_field.banks("WE", split)), x, data[:, 2],
               frame_shift.forecast("WE", 5, x, split))
        return
    for bank, x, y, ref, _ in ladder.phase.batches("WE", 5, split):
        control = next(c for i, c in enumerate(ladder.phase.options(bank, x, ref, 5))
                       if i == ladder.INDEX["WE", 5])
        yield bank, x, y, control


def evaluate(split):
    rows = []
    for bank, x, y, control in batches(split):
        options = list(calls(bank, x, control))
        for c in options:
            assert np.all(norm(c[:, :2] - x[:, 1, :2]) + c[:, 2] <= x[:, 1, 2] + 1e-5)
        rows.append(np.column_stack([score(c, y) for c in options]))
    return np.vstack(rows)


def main():
    dev = np.vstack([evaluate(s) for s in ladder.phase.TRAIN])
    choice = 1 + int(dev[:, 1:].mean(0).argmax())
    print("dev", choice, (100 * dev.mean(0)).round(4))
    first, second, hand = map(evaluate, ladder.TEST)
    s31 = np.vstack([first, second])
    mixed = np.vstack([evaluate("S30S1"), dev, s31])
    for name, a in (("hand", hand), ("S31", s31), ("mixed", mixed)):
        print(name, ladder.summary(a[:, 0]), ladder.summary(a[:, choice]),
              ladder.phase.guard(a, choice))


if __name__ == "__main__":
    main()
