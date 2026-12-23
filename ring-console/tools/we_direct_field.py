"""Grid-free replay preserving the radial query and downstream adjustments."""
from unittest.mock import patch
import numpy as np
from replay import grid_train, grid_learning_curve, resolution_check, gap_travel_check
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def direct(key,t,bank,x):
    p = x[:,1,:2]
    triples = bank[:, t-3:t]
    outer, inner, _ = np.median(triples[:,:,2],axis=0)
    prev = p-grid_train.field.unit(p-677.5)*(outer-inner)
    proxy = np.stack([np.c_[center,np.full(len(x),radius)]
                      for center,radius in ((prev,outer),(p,inner))],axis=1)
    z = grid_train.field.fit_predict(key,t,triples,proxy)
    if t==3:
        z = grid_train.terrain_heading.correct(proxy,z,grid_train.hybrid.layers(key)[2])
    factor = x[:,1,2:]/inner
    return np.c_[p+(z[:,:2]-p)*factor,z[:,2:]*factor]


def lookup(key,t,bank,x,threshold):
    z = direct(key,t,bank,x)
    return z,z.copy(),np.zeros(len(x),bool)


def replay(t,s,isolated=True):
    def run():
        if s=='gameplay':
            a,_ = f.collect('WE',t)
            return a[:,:2],a[:,2],f.frame_shift.forecast('WE',t,a[:,:2],s)
        rows = []
        for b,x,y,z,_ in f.ladder.phase.batches('WE',t,s):
            call = list(f.ladder.phase.options(b,x,z,t))[f.ladder.INDEX['WE',t]]
            rows.append((x,y,call))
        return tuple(np.concatenate(v) for v in zip(*rows))

    x,y,base = run()
    if isolated:
        # Keep the original grid inside R3's cross-fitted angle adjustment.
        if s in f.ladder.TEST:
            with patch.object(resolution_check,'predict',lookup):
                pair,truth,alt = run()
        else:
            if __package__:
                from . import outward_probe as op
            else:
                import outward_probe as op
            rows = []
            for b,obs,label in gap_travel_check.cases('WE',t,s):
                raw = direct('WE',t,b,obs)
                if t==3:
                    raw = op.extend(b,obs,op.adjust('WE',b,obs,raw))
                call = list(f.ladder.phase.options(b,obs,raw,t))[f.ladder.INDEX['WE',t]]
                rows.append((obs,label,call))
            pair,truth,alt = map(np.concatenate,zip(*rows))
    else:
        with patch.object(grid_learning_curve,'estimate',direct), patch.object(resolution_check,'predict',lookup):
            pair,truth,alt = run()
    np.testing.assert_array_equal(pair,x)
    np.testing.assert_array_equal(truth,y)
    np.testing.assert_allclose(base[:,2],alt[:,2])
    assert np.all(norm(alt[:,:2]-x[:,1,:2])+alt[:,2]<=x[:,1,2]+1e-5)
    return np.c_[score(base,y),score(alt,y),score(.5*(base+alt),y),norm(base[:,:2]-alt[:,:2])]


def run(t):
    hand = replay(t,'gameplay')
    recent = np.vstack([replay(t,s) for s in f.ladder.TEST[:2]])
    for name,a in [('hand',hand),('S31',recent)]:
        print(t,name,[f.ladder.summary(v) for v in a[:,:3].T],flush=True)
    mixed = np.vstack([recent,*[replay(t,s) for s in ('S30S1',*f.ladder.phase.TRAIN)]])
    print(t,'mixed',[f.ladder.summary(v) for v in mixed[:,:3].T],
          'shift',np.percentile(mixed[:,3],[50,90,100]).round(2),
          'hindsight best of two',100*mixed[:,:2].max(1).mean(),flush=True)
    print('largest shift: base/direct/half/px',mixed[mixed[:,3].argmax()].round(4))


if __name__=='__main__':
    for target in (3,4,5):
        run(target)
