"""WE R5: recurring absolute destinations above a random-bearing null."""
import numpy as np
from scipy.special import i0e
from scipy.spatial.distance import cdist
from replay.recent_heading import norm, score
if __package__:
    from .charlie_we5 import batches, ladder
else:
    from charlie_we5 import batches, ladder


def predictions(bank, x, control):
    yield "pinned", control
    p = x[:, 1, :2]
    room = x[:, 1, 2:] - control[:, 2:]
    src, dst = bank[:, 3, :2], bank[:, 4, :2]
    travel = norm(dst - src)
    radial = cdist(dst, src)
    separation = cdist(dst, dst)
    feasible = cdist(p, dst) <= room
    prior = np.exp(-.5 * (cdist(control[:, :2], dst) / room)**2)
    for width in (8., 16., 32.):
        observed = np.exp(-.5 * (separation / width)**2)
        # Expected KDE under uniform rotations of each measured R4->R5
        # move around its own R4 center, preserving its travel distance.
        exposure = np.exp(-.5 * ((radial - travel) / width)**2)
        exposure *= i0e(radial * travel / width**2)
        # Require independent support: don't count the anchor's own path.
        np.fill_diagonal(observed, 0.)
        np.fill_diagonal(exposure, 0.)
        count, expected = observed.sum(1), exposure.sum(1)
        excess = np.maximum(0., count - expected) / (1. + expected)
        support = (separation <= width).sum(1) >= 2
        w = feasible * prior * (excess * support)
        mass = w.sum(1, keepdims=True)
        shift = (w @ dst - mass * control[:, :2]) / (mass + 1.)
        for gain in (.25, .5, 1.):
            yield (width, gain), np.c_[control[:, :2] + gain * shift, control[:, 2]]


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
                  ladder.phase.guard(a, choice), "changed", sum(abs(a[:, choice]-a[:, 0]) > 1e-8))


if __name__ == "__main__":
    main()
