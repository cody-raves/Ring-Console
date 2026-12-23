"""World's Edge: separate heading and travel errors after calls are frozen."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import fresh_local as local
else:
    import fresh_local as local

ladder = local.ladder


def audit(x, z, y):
    p = x[:, 1, :2]
    v = z[:, :2] - p
    assert np.all(norm(v) + z[:, 2] <= x[:, 1, 2] + 1e-5)
    # Post-reveal diagnostics only; never feed these substitutions to predictors.
    w = y[:, :2] - p
    along = np.where((norm(w) > 0)[:, None], unit(w), unit(v))
    directions = np.c_[p + norm(v)[:, None] * along, z[:, 2]]
    travel = np.c_[p + norm(w)[:, None] * unit(v), z[:, 2]]
    return np.column_stack([score(c, y) for c in (z, np.c_[p, z[:, 2]], directions, travel)])


def replay(t, s):
    if s == 'gameplay':
        a, _ = local.collect('WE', t)
        x = a[:, :2]
        return audit(x, local.frame_shift.forecast('WE', t, x, s), a[:, 2])
    rows = []
    for bank, x, y, ref, _ in ladder.phase.batches('WE', t, s):
        z = list(ladder.phase.options(bank, x, ref, t))[ladder.INDEX['WE', t]]
        rows.append(audit(x, z, y))
    return np.vstack(rows)


if __name__ == '__main__':
    for t in (3, 4, 5):
        hand = replay(t, 'gameplay')
        s31 = np.vstack([replay(t, s) for s in ladder.TEST[:2]])
        mixed = np.vstack([s31, *[replay(t, s) for s in ('S30S1', *ladder.phase.TRAIN)]])
        for name, a in [('hand', hand), ('S31', s31), ('mixed', mixed)]:
            print(t, name, len(a), 'base/stay/true heading/true travel',
                  (100*a.mean(0)).round(3), 'hits', sum(a[:, 0] >= .8),
                  'severe', sum(a[:, 0] < .3), flush=True)
