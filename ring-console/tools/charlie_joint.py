"""Private WE R5 replay: conditional joint estimate of travel and heading."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from .charlie_we5 import batches, ladder
else:
    from charlie_we5 import batches, ladder


def predictions(bank, x, control):
    yield "pinned", control
    p = x[:, 1, :2]
    room = x[:, 1, 2:] - control[:, 2:]
    before, after = bank[:, 3], bank[:, 4]
    move = (after[:, :2] - before[:, :2]) / (before[:, 2:] - after[:, 2:])
    move /= np.maximum(1., norm(move)[:, None])
    v = (control[:, :2] - p) / room
    alignment = unit(v) @ unit(move).T
    dist = norm(p[:, None] - before[:, :2])
    for width in (40., 100.):
        for sharp in (1., 5.):
            w = np.exp(-.5 * (dist / width)**2 + sharp * (alignment - 1))
            mass = w.sum(1, keepdims=True)
            # Smoothed geometric median: joint heading and travel, robust to
            # opposite moves. Shrink toward the control when support is low.
            center = v
            for _ in range(8):
                weights = w / np.hypot(norm(center[:, None] - move), .1)
                center = weights @ move / np.maximum(weights.sum(1, keepdims=True), 1e-12)
            for gain in (.25, .5):
                step = v + gain * mass / (mass + 1) * (center - v)
                yield (width, sharp, gain), np.c_[p + room * step, control[:, 2]]


def evaluate(split):
    rows = []
    for bank, x, y, control in batches(split):
        calls = dict(predictions(bank, x, control))
        for c in calls.values():
            assert np.all(norm(c[:, :2] - x[:, 1, :2]) + c[:, 2] <= x[:, 1, 2] + 1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls.values()]))
    return list(calls), np.vstack(rows)


def main():
    assert ladder.INDEX["WE", 5] == 1
    dev = np.vstack([evaluate(s)[1] for s in ladder.phase.TRAIN])
    best = 1 + int(dev[:, 1:].mean(0).argmax())
    eligible = [i for i in range(dev.shape[1]) if ladder.phase.guard(dev, i)]
    guarded = max(eligible, key=lambda i: dev[:, i].mean())
    names, hand = evaluate("gameplay")
    s31 = np.vstack([evaluate(s)[1] for s in ladder.TEST[:2]])
    mixed = np.vstack([evaluate("S30S1")[1], dev, s31])
    for mode, choice in (("mean", best), ("guarded", guarded)):
        print("dev-selected", mode, names[choice])
        for name, a in (("dev", dev), ("hand", hand), ("S31", s31), ("mixed", mixed)):
            print(name, ladder.summary(a[:, 0]), ladder.summary(a[:, choice]),
                  ladder.phase.guard(a, choice))


if __name__ == "__main__":
    main()
