"""Measure information lost by replacing the observed approach with a radial proxy."""
import numpy as np
from ring_console.direction_field import fit_predict
from replay.recent_heading import norm, unit, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def variants(t, b, x, z):
    yield z
    p = x[:, 1, :2]
    fake = x.copy()
    fake[:, 0, :2] = p - unit(p - 677.5)*(x[:, 0, 2:] - x[:, 1, 2:])
    both = fit_predict('WE', t, b[:, t-3:t], np.vstack([x, fake]))
    actual, radial = np.split(both[:, :2], 2)
    room = x[:, 1, 2:] - z[:, 2:]
    for gain in (.5, 1., -.5):
        move = z[:, :2] - p + gain*(actual-radial)
        yield np.c_[p + move / np.maximum(1, norm(move)[:, None]/room), z[:, 2]]


def evaluate(t, s):
    rows = []
    for bank, x, y, ref, _ in f.ladder.phase.batches('WE', t, s):
        if s == 'gameplay':
            a, _ = f.collect('WE', t)
            x, y = a[:, :2], a[:, 2]
            z = f.frame_shift.forecast('WE', t, x, s)
        else:
            z = list(f.ladder.phase.options(bank, x, ref, t))[f.ladder.INDEX['WE', t]]
        calls = list(variants(t, bank, x, z))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2] <= x[:, 1, 2]+1e-5)
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == '__main__':
    for t in (3, 4, 5):
        hand = evaluate(t, 'gameplay')
        dev = np.vstack([evaluate(t, s) for s in f.ladder.phase.TRAIN])
        s31 = np.vstack([evaluate(t, s) for s in f.ladder.TEST[:2]])
        mixed = np.vstack([evaluate(t, 'S30S1'), dev, s31])
        for name, a in [('hand', hand), ('dev', dev), ('S31', s31), ('mixed', mixed)]:
            print(t, name, (100*a.mean(0)).round(3), (a>=.8).sum(0), (a<.3).sum(0), flush=True)
