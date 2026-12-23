"""WE R4: does the prior bend help when nearby historical pulls disagree?"""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import conflict_probe, prefix_vote, fresh_local
    from .bravo_we4 import batches, ladder, left
else:
    import conflict_probe, prefix_vote, fresh_local
    from bravo_we4 import batches, ladder, left


def history(split):
    if split != "gameplay":
        return prefix_vote.prefixes("WE", 4, split)
    early, _ = fresh_local.collect("WE", 3)
    late, _ = fresh_local.collect("WE", 4)
    # Match only the shared measured R2/R3, allowing one pixel of refitting.
    match = np.max(abs(early[:, None, 1:] - late[None, :, :2]), axis=(2, 3)) <= 1.
    assert np.all(match.sum(0) == 1) and np.all(match.sum(1) <= 1)
    return np.concatenate((early[match.argmax(0), :1], late[:, :2]), axis=1)


def features(h):
    first, last = prefix_vote.moves(h[:, :3]).transpose(1, 0, 2)
    axis = unit(last)
    bend = np.column_stack(((first*axis).sum(1), (first*left(axis)).sum(1)))
    return last, bend


def calls(bank, h, ref):
    p, q = h[:, 2, :2], bank[:, 2, :2]
    delta = ref[:, :2] - p
    last, bend = features(h)
    prev, turns = features(bank)
    d2 = (norm(p[:, None]-q)/60.)**2 + norm(last[:, None]-prev)**2
    v = unit(bank[:, 3, :2]-q)

    def vote(distance):
        w = np.exp(-.5*(distance-distance.min(1, keepdims=True)))
        return (w@v)/w.sum(1, keepdims=True)

    pair = vote(d2)
    full = vote(d2 + (norm(bend[:, None]-turns)/.75)**2)
    # Isolate the incremental evidence from adding R1 to the pinned call.
    direction = unit(unit(delta) + .5*(full-pair))
    changed = np.c_[p + norm(delta)[:, None]*direction, ref[:, 2]]
    active = conflict_probe.margin(bank, h[:, 1:], 4) < 40
    return active, np.where(active[:, None], changed, ref)


def evaluate(split):
    prefix = history(split)
    rows = []
    for bank, pair, y, ref in batches(split):
        h = prefix[len(rows):len(rows)+len(pair)]
        np.testing.assert_allclose(h[:, 1:], pair)
        active, z = calls(bank, h, ref)
        assert np.all(norm(z[:, :2]-pair[:, 1, :2])+z[:, 2] <= pair[:, 1, 2]+1e-5)
        rows.extend(np.c_[active, score(ref, y), score(z, y)])
    assert len(rows) == len(prefix)
    return np.vstack(rows)


if __name__ == "__main__":
    first, second, hand = map(evaluate, ladder.TEST)
    s31 = np.vstack((first, second))
    mixed = np.vstack([s31]+[evaluate(s) for s in ("S30S1", *ladder.phase.TRAIN)])
    for name, a in (("S31", s31), ("mixed", mixed), ("hand", hand)):
        for label, part in (("ambiguous", a[a[:, 0] == 1]), ("all", a)):
            print(name, label, ladder.summary(part[:, 1]), ladder.summary(part[:, 2]))
