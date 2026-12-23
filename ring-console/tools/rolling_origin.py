"""Test the guide's rolling origin on visible prefixes, separately by phase."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import prefix_vote as pv
else:
    import prefix_vote as pv


def frame(a,rolling):
    # A -> B defines the old heading; C is the current measured parent.
    b,c = a[:,-2,:2],a[:,-1,:2]
    anchor = a[:,-3,:2] if rolling and a.shape[1]>2 else np.full_like(b,677.5)
    u = unit(b-anchor)
    side = np.c_[-u[:,1],u[:,0]]
    radius = a[:,-1,2]
    def project(v):
        return np.c_[(v*u).sum(1),(v*side).sum(1)]/radius[:,None]
    origin = project(c-anchor)
    reach = project(c-b)
    hit = (origin[:,0]>=0)&(abs(origin[:,1])<=1) | (norm(origin)<=1)
    return np.c_[origin,reach,hit],np.stack([u,side],axis=1)


def options(bank,a,ref,t):
    assert a.shape[1]==t-1
    p = a[:,-1,:2]
    q = bank[:,t-2,:2]
    room = a[:,-1,2]-ref[:,2]
    v = (ref[:,:2]-p)/room[:,None]
    move = (bank[:,t-1,:2]-q)/(bank[:,t-2,2]-bank[:,t-1,2])[:,None]
    yield ref
    for rolling in (False,True):
        f,axes = frame(a,rolling)
        g,prior = frame(bank[:,:t-1],rolling)
        local = np.einsum("nij,nj->ni",prior,move)
        # Mirror example across the axis, reversing its lateral component.
        g = np.vstack([g,g*[1,-1,1,-1,1]])
        local = np.vstack([local,local*[1,-1]])
        for width in (.3,.8):
            w = np.exp(-.5*(norm(f[:,None]-g)/width)**2)
            count = w.sum(1,keepdims=True)
            mean = w@local/(count+.25)
            pred = np.einsum("ni,nij->nj",mean,axes)
            gain = count/(count+3)
            for step in (pred, v+.25*gain*(pred-v),unit(unit(v)+gain*pred)*norm(v)[:,None]):
                bounded = step/np.maximum(1,norm(step)[:,None])
                yield np.c_[p+room[:,None]*bounded,ref[:,2]]


def evaluate(k,t,s,restricted=False):
    x = pv.prefixes(k,t,s)
    rows = []
    for b,pair,y,z,_ in pv.ladder.phase.batches(k,t,s):
        a = x[len(rows):len(rows)+len(y)]
        np.testing.assert_allclose(a[:,-2:],pair)
        ref = next(c for i,c in enumerate(pv.ladder.phase.options(b,pair,z,t))
                   if i==pv.ladder.INDEX[k,t])
        calls = list(options(b,a,ref,t))
        if restricted:
            f,_ = frame(a,True)
            travel = norm(pair[:,1,:2]-pair[:,0,:2])/(pair[:,0,2]-pair[:,1,2])
            mask = (f[:,2]>0)&(travel>=.9)
            calls = [np.where(mask[:,None],c,ref) for c in calls]
        for c in calls:
            assert np.all(norm(c[:,:2]-pair[:,1,:2])+c[:,2]<=pair[:,1,2]+1e-6)
        if t==3:
            np.testing.assert_allclose(calls[1:7],calls[7:])
        rows.extend(np.column_stack([score(c,y) for c in calls]))
    assert len(rows)==len(x)
    return np.vstack(rows)


def restricted_test(k):
    ladder = pv.ladder
    idx = 12 if k=="WE" else 8
    groups = [evaluate(k,4,s,True) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
    for a in (np.vstack(groups[:-1]),np.vstack(groups[-3:-1]),*groups[-3:]):
        d = a[:,idx]-a[:,0]
        print(k,"strong",ladder.summary(a[:,0]),ladder.summary(a[:,idx]),sum(d>0),sum(d<0))


if __name__=="__main__":
    for k in ("WE","SP"):
        restricted_test(k)
    ladder = pv.ladder
    for k,t in ladder.INDEX:
        train = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
        fixed = 1+int(train[:,1:7].mean(0).argmax())
        rolling = 7+int(train[:,7:].mean(0).argmax())
        print(k,t,fixed,rolling,"dev",(100*train[:,[0,fixed,rolling]].mean(0)).round(3),flush=True)
        first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
        public = np.vstack([first,second])
        mixed = np.vstack([evaluate(k,t,"S30S1"),train,public])
        for a in (mixed,public,second,hand):
            print([ladder.summary(c) for c in a[:,[0,fixed,rolling]].T],flush=True)
