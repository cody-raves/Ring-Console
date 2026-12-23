"""Paired R4 replay, center/radius noise and per-match resampling."""
from unittest.mock import patch
import numpy as np
from replay.recent_heading import score
if __package__:
    from . import we_conflict_refit as c
else:
    import we_conflict_refit as c


def blind(pairs):
    """Offline WE R4 comparison. Input measured R2 and R3; no R4 labels."""
    x = np.asarray(pairs, dtype=float)
    if x.ndim!=3 or x.shape[1:]!=(2,3):
        raise ValueError("Expected measured R2 and R3 pairs")
    primary = c.f.frame_shift.forecast('WE',4,x,'gameplay')
    with patch.object(c.field,'vectors',c.vectors):
        candidate = c.f.frame_shift.forecast('WE',4,x,'gameplay')
    return primary, candidate


def jitter(s, rng, n=16):
    if s=='gameplay':
        a,_ = c.f.collect('WE',4)
        x,y = a[:,:2],a[:,2]
    else:
        _,x,y,_,_ = next(c.f.ladder.phase.batches('WE',4,s))
    pairs = np.tile(x,(n+1,1,1))
    pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
    truth = np.tile(y,(n+1,1))
    values = []
    for method in (c.original,c.vectors):
        with patch.object(c.field,'vectors',method):
            z = c.f.frame_shift.forecast('WE',4,pairs,s)
        values.append(score(z,truth).reshape(n+1,-1))
    result = np.stack(values,axis=2)
    np.testing.assert_allclose(result[0],c.check(4,s)[:,:2])
    if s=='gameplay':
        np.testing.assert_allclose(result[0],np.column_stack([score(z,y) for z in blind(x)]))
    return result


def report(name,a,rng):
    d = (a[:,1]-a[:,0])*100
    boot = rng.choice(d,(5000,len(d))).mean(1)
    print(name,len(d),'delta',d.mean().round(3),'interval',np.percentile(boot,[2.5,97.5]).round(3),
          'excluding best', ((d.sum()-max(d))/(len(d)-1)).round(3),
          'hits gained/lost',sum((a[:,1]>=.8)&(a[:,0]<.8)),sum((a[:,1]<.8)&(a[:,0]>=.8)))


if __name__=='__main__':
    rng = np.random.default_rng(512)
    first,last,hand = [jitter(s,rng) for s in c.f.ladder.TEST]
    recent = np.concatenate([first,last],axis=1)
    for name,values in [('hand',hand),('S31',recent)]:
        report(name,values[0],rng)
        noisy = values[1:]
        print('noise wins',sum(noisy[:,:,1].mean(1)>noisy[:,:,0].mean(1)),
              'mean', (100*noisy.mean((0,1))).round(3), 'hits',(noisy>=.8).sum(1).mean(0),
              'severe',(noisy<.3).sum(1).mean(0))
    older = [c.check(4,s)[:,:2] for s in ('S30S1',*c.f.ladder.phase.TRAIN)]
    report('mixed',np.vstack([recent[0],*older]),rng)
