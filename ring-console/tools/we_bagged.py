"""Half-history forecasts as a small robust correction, not added matches."""
from unittest.mock import patch
import numpy as np
from replay import transfer_field, grid_learning_curve
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f, outward_probe as op
else:
    import fresh_local as f, outward_probe as op


def predict(t, s, b, x, z, rng):
    modern = s in f.ladder.TEST
    sources = transfer_field.banks('WE', s) if modern else (b,)
    calls = []
    for _ in range(3):
        orders = [rng.permutation(len(bank)) for bank in sources]
        for parity in (0, 1):
            parts = tuple(bank[order[parity::2]] for bank, order in zip(sources, orders))
            if modern:
                with patch.object(transfer_field, 'banks', return_value=parts):
                    c = f.frame_shift.forecast('WE', t, x, s)
            else:
                history = parts[0]
                c = grid_learning_curve.estimate('WE', t, history, x)
                if t == 3:
                    c = op.extend(history, x, op.adjust('WE', history, x, c))
                c = list(f.ladder.phase.options(history, x, c, t))[f.ladder.INDEX['WE', t]]
            calls.append(c[:, :2])
    center = np.median(calls, axis=0)
    p = x[:, 1, :2]
    v = center-p
    target = p + v/np.maximum(1, norm(v)[:, None]/(x[:, 1, 2:]-z[:, 2:]))
    return np.c_[z[:, :2]+.25*(target-z[:, :2]), z[:, 2]]


def evaluate(t, s, seed=641):
    rng = np.random.default_rng(seed)
    rows = []
    for bank, x, y, ref, _ in f.ladder.phase.batches('WE', t, s):
        if s == 'gameplay':
            a, _ = f.collect('WE', t)
            x, y = a[:, :2], a[:, 2]
            z = f.frame_shift.forecast('WE', t, x, s)
        else:
            z = list(f.ladder.phase.options(bank, x, ref, t))[f.ladder.INDEX['WE', t]]
        alt = predict(t, s, bank, x, z, rng)
        assert np.all(norm(alt[:, :2]-x[:, 1, :2])+alt[:, 2]<=x[:, 1, 2]+1e-5)
        rows.append(np.c_[score(z,y), score(alt,y)])
    return np.vstack(rows)


def run(t):
    hand = evaluate(t, 'gameplay')
    recent = np.vstack([evaluate(t, s) for s in f.ladder.TEST[:2]])
    for name, a in [('hand',hand), ('S31',recent)]:
        print(t, name, [f.ladder.summary(v) for v in a.T], flush=True)
    mixed = np.vstack([recent, *[evaluate(t, s) for s in ('S30S1', *f.ladder.phase.TRAIN)]])
    print(t, 'mixed', [f.ladder.summary(v) for v in mixed.T], flush=True)


if __name__ == '__main__':
    for target in (3, 4, 5):
        run(target)
