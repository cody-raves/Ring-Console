"""Fit a separate regularized set of movement coefficients at each grid node."""
import numpy as np
from unittest.mock import patch
from ring_console import direction_field as field
from replay.recent_heading import score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f

original = field.fit_predict


def local(key,target,history,pairs,*,gain=1.5,correction=.9,penalty=6.):
    if key!='WE':
        return original(key,target,history,pairs,gain=gain,correction=correction,penalty=penalty)
    b = history
    p = pairs[:,1,:2]
    ratio = float(np.median(b[:,2,2]/b[:,1,2])) if target==3 else .5
    room = pairs[:,1,2:]*(1-ratio)
    anchor = field.fit(b,ratio,target,penalty)
    design = field.vectors(b[:,:2],b,ratio,target,leave_out=True)
    truth = field.bound((b[:,2,:2]-b[:,1,:2])/(b[:,1,2:]*(1-ratio)))
    residual = truth-design@anchor
    distance = field.norm(p[:,None]-b[:,1,:2])[...,0]
    weights = np.exp(-.5*(distance/95.)**2)
    gram = design.transpose(0,2,1)@design
    k = len(anchor)
    system = (weights@gram.reshape(len(b),-1)).reshape(len(p),k,k)+penalty*np.eye(k)
    rhs = weights@np.einsum('nij,ni->nj',design,residual)
    coef = anchor+np.linalg.solve(system,rhs[...,None])[...,0]
    raw = np.einsum('nij,nj->ni',field.vectors(pairs,b,ratio,target),coef)
    centers = p+room*field.bound(raw*gain)
    if correction:
        centers = field.refine(centers,p,room,b,{3:45,4:30,5:18}[target],
                               {3:25,4:18,5:10}[target],correction,target)
    return np.c_[centers,pairs[:,1,2]*ratio]


def evaluate(t,s):
    def run(method):
        with patch.object(field,'fit_predict',method):
            if s=='gameplay':
                a,_ = f.collect('WE',t)
                return score(f.frame_shift.forecast('WE',t,a[:,:2],s),a[:,2])
            rows = []
            for b,x,y,z,_ in f.ladder.phase.batches('WE',t,s):
                call = list(f.ladder.phase.options(b,x,z,t))[f.ladder.INDEX['WE',t]]
                assert np.all(field.norm(call[:,:2]-x[:,1,:2])[:,0]+call[:,2]<=x[:,1,2]+1e-5)
                rows.append(score(call,y))
            return np.concatenate(rows)
    return np.column_stack([run(method) for method in (original,local)])


def run(t):
    hand = evaluate(t,'gameplay')
    recent = np.vstack([evaluate(t,s) for s in f.ladder.TEST[:2]])
    mixed = np.vstack([recent,*[evaluate(t,s) for s in ('S30S1',*f.ladder.phase.TRAIN)]])
    for a in (hand,recent,mixed):
        print(t,[f.ladder.summary(c) for c in a.T],flush=True)


if __name__=='__main__':
    for target in (3,4,5):
        run(target)
