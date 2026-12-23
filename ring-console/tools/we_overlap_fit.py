"""Fit displacement weights to smoothed IoU with bounded movement."""
from functools import partial
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize, check_grad
from ring_console import direction_field as field
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f

ridge = field.fit


def objective(w, design, truth, ratio, anchor, penalty):
    raw = design @ w
    length = np.maximum(norm(raw), 1.)[:, None]
    move = raw/length
    delta = move-truth
    dist = np.sqrt(norm(delta)**2+.025**2)
    scale = .5*(1-ratio)/ratio
    d = np.minimum(1., scale*dist)
    h = np.sqrt(1-d*d)
    lens = np.arccos(d)-d*h
    loss = (1-lens/(np.pi-lens)).sum()+.5*penalty*np.sum((w-anchor)**2)
    grad = delta*(2*np.pi*h*scale/((np.pi-lens)**2*dist))[:, None]
    radial = (grad*move).sum(1, keepdims=True)*move
    grad = (grad-np.where(length>1, radial, 0))/length
    return loss, np.einsum('ijk,ij->k',design,grad)+penalty*(w-anchor)


def fit(bank, ratio, target, penalty=3., *, amount, aligned=False):
    anchor = ridge(bank, ratio, target, penalty)
    if aligned:
        # Match the query representation used at grid nodes, retaining
        # measured approaches in all reference rows. Drop self explicitly.
        pair = bank[:, :2].copy()
        p = pair[:, 1, :2]
        pair[:, 0, :2] = p-field.unit(p-677.5)*(pair[:, 0, 2:]-pair[:, 1, 2:])
        design = 1.5*np.concatenate([field.vectors(pair[i:i+1],np.delete(bank,i,axis=0),
                                                    ratio,target) for i in range(len(bank))])
    else:
        design = 1.5*field.vectors(bank[:, :2],bank,ratio,target,leave_out=True)
    truth = field.bound((bank[:, 2, :2]-bank[:, 1, :2])/(bank[:, 1, 2:]*(1-ratio)))
    result = minimize(objective, anchor, args=(design,truth,ratio,anchor,penalty),
                      method='L-BFGS-B', jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return anchor+amount*(result.x-anchor)


def evaluate(t, s, aligned=False):
    def run(method):
        with patch.object(field,'fit',method):
            if s=='gameplay':
                a,_ = f.collect('WE',t)
                calls = f.frame_shift.forecast('WE',t,a[:, :2],s)
                return score(calls,a[:, 2])
            rows = []
            for b,x,y,z,_ in f.ladder.phase.batches('WE',t,s):
                calls = list(f.ladder.phase.options(b,x,z,t))[f.ladder.INDEX['WE',t]]
                assert np.all(norm(calls[:, :2]-x[:, 1, :2])+calls[:, 2]<=x[:, 1, 2]+1e-5)
                rows.append(score(calls,y))
            return np.concatenate(rows)
    return np.column_stack([run(ridge),run(partial(fit,amount=.25,aligned=aligned)),
                            run(partial(fit,amount=1.,aligned=aligned))])


def verify():
    rng = np.random.default_rng(423)
    design = rng.normal(size=(50,2,8))
    truth = field.bound(rng.normal(size=(50,2)))
    w = rng.normal(size=8)*.4
    for ratio in (.5,.615):
        args = (design,truth,ratio,w,6.)
        error = check_grad(lambda u:objective(u,*args)[0],lambda u:objective(u,*args)[1],w)
        assert error < 1e-4, error


def run(t):
    hand = evaluate(t,'gameplay')
    dev = np.vstack([evaluate(t,s) for s in f.ladder.phase.TRAIN])
    recent = np.vstack([evaluate(t,s) for s in f.ladder.TEST[:2]])
    for name,a in [('hand',hand),('dev',dev),('S31',recent)]:
        print(t,name,[f.ladder.summary(v) for v in a.T],flush=True)
    mixed = np.vstack([evaluate(t,'S30S1'),dev,recent])
    print(t,'mixed',[f.ladder.summary(v) for v in mixed.T],flush=True)


if __name__=='__main__':
    verify()
    for t in (3,4,5):
        run(t)
