"""Simulate limited-budget acquisition from a prior split, with no outcome access."""
from unittest.mock import patch
import numpy as np
from scipy.spatial.distance import cdist
from replay import transfer_field, forward_data
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def pick(history, candidates, n, method):
    """Only parent locations are visible to selection."""
    assert history.shape[1]==candidates.shape[1]==2
    nearest = cdist(candidates,history).min(1)
    pair = cdist(candidates,candidates)
    chosen = []
    for _ in range(n):
        if method=='gap':
            value = nearest.copy()
        elif method=='coverage':
            # Prefer a new center that covers multiple otherwise isolated games.
            gain = np.exp(-.5*(pair/40)**2)-np.exp(-.5*(nearest[:,None]/40)**2)
            value = np.maximum(gain,0).sum(0)
        else:
            raise ValueError(method)
        value[chosen] = -np.inf
        chosen.append(value.argmax())
        nearest = np.minimum(nearest,pair[:,chosen[-1]])
    return np.sort(chosen)


def evaluate(t,s,n=10,repeats=12,shared=False):
    public,tourney = transfer_field.banks('WE',s)
    prior = 'S31S2' if s=='gameplay' else forward_data.TRAIN_FOR[s][-1]
    paths,_,_,aliases = forward_data._snapshot('WE')
    pool = paths[[a=={prior} for a in aliases]]
    candidate = (public[:,None]==pool).all((2,3)).any(1)
    assert candidate.sum()==len(pool) and n<=len(pool)
    old = np.vstack([public[~candidate],tourney])
    parent = 1 if shared else t-2
    p = public[candidate,parent,:2]
    rng = np.random.default_rng(602)
    selections = [np.array([],int),np.arange(len(p))]
    selections += [pick(old[:,parent,:2],p,n,m) for m in ('gap','coverage')]
    selections += [rng.choice(len(p),n,replace=False) for _ in range(repeats)]
    if s=='gameplay':
        a,_ = f.collect('WE',t)
        x,y = a[:,:2],a[:,2]
    else:
        _,x,y,_,_ = next(f.ladder.phase.batches('WE',t,s))
    results = []
    for selected in selections:
        keep = ~candidate
        keep[np.flatnonzero(candidate)[selected]] = True
        with patch.object(transfer_field,'banks',return_value=(public[keep],tourney)):
            z = f.frame_shift.forecast('WE',t,x,s)
        assert np.all(norm(z[:,:2]-x[:,1,:2])+z[:,2]<=x[:,1,2]+1e-5)
        results.append(score(z,y))
    return np.stack(results)


def run(t,shared=False):
    hand = evaluate(t,'gameplay',shared=shared)
    first,last = [evaluate(t,s,shared=shared) for s in f.ladder.TEST[:2]]
    for name,a in [('hand',hand),('split1',first),('split2',last),('S31',np.hstack([first,last]))]:
        avg = a.mean(1)*100
        print(t,name,'old full gap cover random',np.r_[avg[:4],avg[4:].mean()].round(3),
              'random range',np.percentile(avg[4:],[0,100]).round(2),
              'hits',(a[:4]>=.8).sum(1),'severe',(a[:4]<.3).sum(1),flush=True)


if __name__=='__main__':
    for target in (3,4,5):
        run(target)
