"""Refit the grid with local agreement features, excluding the training target."""
from unittest.mock import patch
import numpy as np
from ring_console import direction_field as field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f

original = field.vectors


def vectors(pairs, bank, ratio, target, *, leave_out=False, mode='attenuate'):
    base = original(pairs, bank, ratio, target, leave_out=leave_out)
    q = bank[:, 1, :2]
    moves = unit(bank[:, 2, :2]-q)
    distance = norm(pairs[:, None, 1, :2]-q)
    if leave_out:
        np.fill_diagonal(distance, np.inf)
    width = {3:40., 4:25., 5:25.}[target]
    w = np.exp(-.5*(distance/width)**2)
    # Pair-weighted mean of (1 - dot product)/2. Zero with a lone vote.
    opposition = .5*np.maximum(0, w.sum(1)**2-norm(w@moves)**2)
    conflict = opposition/(1+w.sum(1)**2-(w*w).sum(1))
    narrow = base[:, :, 4:11]*conflict[:, None, None]
    if mode=='attenuate':
        base[:, :, 4:11] -= narrow
        return base
    return np.concatenate([base, narrow], axis=2)


def check(t, split):
    def replay(mode):
        rows = []
        def override(*args, **kwargs):
            return vectors(*args, **kwargs, mode=mode)
        with patch.object(field, 'vectors', original if mode=='base' else override):
            if split=='gameplay':
                a, _ = f.collect('WE', t)
                z = f.frame_shift.forecast('WE', t, a[:, :2], split)
                return score(z, a[:, 2])
            for b,x,y,ref,_ in f.ladder.phase.batches('WE',t,split):
                z = list(f.ladder.phase.options(b,x,ref,t))[f.ladder.INDEX['WE',t]]
                assert np.all(norm(z[:, :2]-x[:, 1, :2])+z[:, 2]<=x[:, 1, 2]+1e-5)
                rows.append(score(z,y))
        return np.concatenate(rows)
    return np.column_stack([replay(mode) for mode in ('base','attenuate','learn')])


def run(t):
    hand = check(t, 'gameplay')
    dev = np.vstack([check(t,s) for s in f.ladder.phase.TRAIN])
    recent = np.vstack([check(t,s) for s in f.ladder.TEST[:2]])
    for label,a in [('hand',hand),('dev',dev),('S31',recent)]:
        print(t,label,[f.ladder.summary(c) for c in a.T],flush=True)
    mixed = np.vstack([check(t,'S30S1'),dev,recent])
    print(t,'mixed',[f.ladder.summary(c) for c in mixed.T],flush=True)


if __name__=='__main__':
    for target in (3,4,5):
        run(target)
