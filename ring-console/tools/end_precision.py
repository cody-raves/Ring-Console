"""Hindsight sensitivity, NOT a forecast. R5 is not the R6 endpoint."""
import numpy as np
from replay.forward_data import full
from replay.recent_heading import norm, unit, score


def run(k,t):
    paths,_,splits = full(k)
    parent,y,end = paths[:,t-2],paths[:,t-1],paths[:,4,:2]
    # Retain a fixed phase radius ratio and avoid using measured target motion.
    train = np.array(splits)=='S30S1'
    radius = parent[:,2]*np.median(y[train,2]/parent[train,2])
    room = parent[:,2]-radius
    p = parent[:,:2]
    angles = np.arange(72)*np.pi/36
    for error in (0,10,20,30,40,60,80):
        offset = end[:,None,:]-p[:,None,:]+error*np.c_[np.cos(angles),np.sin(angles)]
        delta = offset/room[:,None,None]
        if t==5:
            step = delta/np.maximum(1,norm(delta)[:,:,None])
        else:
            # Fit a radial interpolation on the oldest split only.
            d = norm(delta)
            bins = np.arange(.25,2.01,.25)
            idx = np.searchsorted(bins,d)
            actual = (y[:,:2]-p)/room[:,None]
            proj = (unit(delta)*actual[:,None]).sum(2)
            length = np.array([np.median(proj[train][idx[train]==j])
                               if (idx[train]==j).any() else .65 for j in range(len(bins)+1)])
            step = unit(delta)*np.clip(length[idx],0,1)[:,:,None]
        c = np.c_[(p[:,None,:]+room[:,None,None]*step).reshape(-1,2),np.repeat(radius,72)]
        scores = score(c,np.repeat(y,72,axis=0)).reshape(-1,72).mean(1)
        recent = np.char.startswith(np.array(splits),'S31')
        print(k,t,error,round(100*scores[~train].mean(),2),round(100*scores[recent].mean(),2))


def clip(v,limit):
    return unit(v)*np.minimum(norm(v),limit)[:,None]


def project(parent,z,e,r):
    p = parent[:,:2]
    e = p+clip(e-p,parent[:,2]-r)
    center = e+clip(z[:,:2]-e,z[:,2]-r)
    return np.c_[p+clip(center-p,parent[:,2]-z[:,2]),z[:,2]]


def blind(k,t):
    if __package__:
        from . import fresh_local as f
    else:
        import fresh_local as f
    groups = {}
    for s in (*f.ladder.TEST,*f.ladder.phase.TRAIN,'S30S1'):
        rows = []
        for b,x,y,z,_ in f.ladder.phase.batches(k,t,s):
            if s=='gameplay':
                a,_ = f.collect(k,t)
                x,y = a[:,:2],a[:,2]
                z = f.frame_shift.forecast(k,t,x,s)
            parent = x[:,1]
            d = norm(parent[:,None,:2]-b[:,t-2,:2])
            w = np.exp(-.5*(d**2-d.min(1,keepdims=True)**2)/50**2)
            e = w@b[:,4,:2]/w.sum(1,keepdims=True)
            r = parent[:,2]*np.median(b[:,4,2]/b[:,t-2,2])
            calls = [z,project(parent,z,e,r),project(parent,z,b[d.argmin(1),4,:2],r)]
            for c in calls:
                assert np.all(norm(c[:,:2]-parent[:,:2])+c[:,2]<=parent[:,2]+1e-5)
            rows.extend(np.column_stack([score(c,y) for c in calls]))
        groups[s] = np.vstack(rows)
    for a in (groups.pop('gameplay'),np.vstack([groups[s] for s in f.ladder.TEST[:2]]),
              np.vstack(list(groups.values()))):
        print(k,t,[f.ladder.summary(v) for v in a.T],flush=True)


def constrain(k,t):
    # How much would a perfect R5 containment constraint change the control?
    from replay.forward_data import cases
    if __package__:
        from . import phase_profiles as phase
    else:
        import phase_profiles as phase
    scores = []
    for s in ('S31S1','S31S2'):
        _,x,end,ids = cases(k,s,5)
        _,_,y,other = cases(k,s,t)
        assert list(ids)==list(other)
        (_,pair,actual,z,_), = phase.batches(k,t,s)
        np.testing.assert_allclose(pair,x[:,t-3:t-1])
        np.testing.assert_allclose(actual,y)
        parent = pair[:,1]
        p = parent[:,:2]
        cols = [score(z,y)]
        for error in (0,10,20,30,40,60,80):
            trials = []
            for angle in np.arange(72)*np.pi/36:
                d = end[:,:2]-p+error*np.array([np.cos(angle),np.sin(angle)])
                c = project(parent,z,p+d,end[:,2])
                assert np.all(norm(c[:,:2]-p)+c[:,2]<=parent[:,2]+1e-5)
                trials.append(score(c,y))
            cols.append(np.mean(trials,axis=0))
        scores.extend(np.column_stack(cols))
    print(k,t,len(scores),np.mean(scores,axis=0)*100)


if __name__=='__main__':
    for key in ('WE','SP'):
        for target in (3,4):
            constrain(key,target)
            blind(key,target)
        for target in (3,4,5):
            run(key,target)
