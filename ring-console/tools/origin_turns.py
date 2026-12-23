"""Compare local votes with and without the turn history starting at map zero."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import prefix_vote as pv
else:
    import prefix_vote as pv

ladder = pv.ladder


def signature(a):
    points = a[:, :, :2]
    v = np.diff(points, axis=1, prepend=np.full_like(points[:, :1], 677.5))
    length = norm(v)
    u = unit(v)
    first, second = u[:, :-1], u[:, 1:]
    cosine = (first*second).sum(-1)
    sine = first[..., 0]*second[..., 1]-first[..., 1]*second[..., 0]
    # Soften the length ratio and suppress undefined turns near zero travel.
    ratio = np.diff(np.log(length+5), axis=1)
    support = np.minimum(1, np.minimum(length[:, :-1], length[:, 1:])/15)
    return np.stack([cosine*support, sine*support, ratio], axis=-1)


def calls(bank, a, ref, t):
    p, q = a[:, -1, :2], bank[:, t-2, :2]
    d = norm(p[:, None]-q)
    local = np.exp(-.5*(d/55)**2)
    moves = unit(bank[:, t-1, :2]-q)
    mass = local.sum(1, keepdims=True)
    heading = ref[:, :2]-p
    yield ref
    diff = signature(a)[:, None]-signature(bank[:, :t-1])
    # Match total vote strength so sparse history alone cannot drive a change.
    for features in (diff[..., :2], diff):
        dist = np.mean(norm(features)**2, axis=-1)
        w = local*np.exp(-.5*dist/.8**2)
        w *= mass/np.maximum(w.sum(1, keepdims=True), 1e-25)
        shift = (w-local)@moves/(mass+1)
        v = unit(unit(heading)+.5*shift)*norm(heading)[:, None]
        np.testing.assert_allclose(norm(v), norm(heading), atol=1e-6)
        yield np.c_[p+v, ref[:, 2]]


def evaluate(k, t, s):
    prefix = pv.prefixes(k, t, s)
    rows = []
    for bank, pair, y, z, _ in ladder.phase.batches(k, t, s):
        a = prefix[len(rows):len(rows)+len(y)]
        assert a.shape[1] == t-1
        np.testing.assert_allclose(a[:, -2:], pair)
        ref = next(c for i, c in enumerate(ladder.phase.options(bank, pair, z, t))
                   if i == ladder.INDEX[k, t])
        predictions = list(calls(bank, a, ref, t))
        # Post-reveal diagnostics only; never eligible for model selection.
        p = pair[:, -1, :2]
        v, truth = ref[:, :2]-p, y[:, :2]-p
        for direction, distance in ((truth, v), (v, truth)):
            axis = np.where((norm(direction)>1e-8)[:, None], unit(direction), unit(distance))
            predictions.append(np.c_[p+axis*norm(distance)[:, None], ref[:, 2]])
        rows.extend(np.column_stack([score(c, y) for c in predictions]))
    assert len(rows) == len(prefix)
    return np.vstack(rows)


if __name__ == "__main__":
    for k, t in ladder.INDEX:
        train = np.vstack([evaluate(k, t, s) for s in ladder.phase.TRAIN])
        i = 1+int(train.mean(0)[1:3].argmax())
        first, second, hand = [evaluate(k, t, s) for s in ladder.TEST]
        public = np.vstack([first, second])
        mixed = np.vstack([evaluate(k, t, "S30S1"), train, public])
        print(k, t, i, "development", (train[:, :3].mean(0)*100).round(3), flush=True)
        print("revealed heading / length", (mixed[:, 3:].mean(0)*100).round(2))
        for a in (mixed, public, hand):
            print(ladder.summary(a[:, 0]), ladder.summary(a[:, i]),
                  ladder.phase.guard(a, i), flush=True)
