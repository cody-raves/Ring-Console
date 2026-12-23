"""Compare rotating whole prior paths around map center with fixed geography."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def bridge(b, x, z, t):
    p = x[:, 1, :2]
    room = x[:, 1, 2:] - z[:, 2:]
    offsets = b[:, t-3:, :2] - 677.5
    anchors = x[:, :, :2] - 677.5
    yield z
    for rotate in (True, False):
        # Same rotation for the entire historical path. Choose angle by the
        # two observed centers only, never by a query's future coordinates.
        dot = (anchors[:, None]*offsets[None, :, :2]).sum((2, 3))
        cross = (anchors[:, None]*offsets[None, :, :2, ::-1]*[-1, 1]).sum((2, 3))
        angle = np.arctan2(cross, dot) if rotate else np.zeros_like(dot)
        path = (np.cos(angle)[..., None, None]*offsets +
                np.sin(angle)[..., None, None]*offsets[..., ::-1]*[-1, 1])
        delta = norm(path[:, :, :2]-anchors[:, None])
        # Retain historical R5 locations, allowing for measurement uncertainty.
        excess = norm(path[:, :, -1]-anchors[:, None, 1]) - (x[:, 1, 2:] - b[:, 4, 2])
        base = z[:, :2]-p
        for width in (20., 50.):
            logw = -.5*((delta[:, :, 0]/(2*width))**2+(delta[:, :, 1]/width)**2)
            for constrained in (False, True):
                weights = np.exp(logw - .5*constrained*(np.maximum(excess, 0)/5)**2)
                step = path[:, :, 2]-path[:, :, 1]
                shift = (weights[..., None]*(step-base[:, None])).sum(1)
                v = base + .35*shift/(1+weights.sum(1, keepdims=True))
                yield np.c_[p + v/np.maximum(1, norm(v)[:, None]/room), z[:, 2]]


def evaluate(t, s):
    rows = []
    for bank, x, y, ref, _ in f.ladder.phase.batches('WE', t, s):
        if s == 'gameplay':
            a, _ = f.collect('WE', t)
            x, y = a[:, :2], a[:, 2]
            z = f.frame_shift.forecast('WE', t, x, s)
        else:
            z = list(f.ladder.phase.options(bank, x, ref, t))[f.ladder.INDEX['WE', t]]
        calls = list(bridge(bank, x, z, t))
        for call in calls:
            assert np.all(norm(call[:, :2]-x[:, 1, :2])+call[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([score(call, y) for call in calls]))
    return np.vstack(rows)


if __name__ == '__main__':
    for t in (3, 4):
        hand = evaluate(t, 'gameplay')
        dev = np.vstack([evaluate(t, s) for s in f.ladder.phase.TRAIN])
        choice = 2 + 2*dev[:, 2::2].mean(0).argmax()
        s31 = np.vstack([evaluate(t, s) for s in f.ladder.TEST[:2]])
        mixed = np.vstack([evaluate(t, 'S30S1'), dev, s31])
        for name, a in [('hand', hand), ('dev', dev), ('S31', s31), ('mixed', mixed)]:
            print(t, name, choice, [f.ladder.summary(c) for c in a[:, [0, choice-1, choice]].T], flush=True)
