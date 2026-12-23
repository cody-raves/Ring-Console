"""Test incremental information in older visible movements, not predicted rings."""
import numpy as np
from replay import forward_data, transfer_check
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def prefixes(k,t,s):
    if s=="S30S1":
        return forward_data.cases(k,"S30S2",3)[0][:,:t-1]
    if s!="gameplay":
        return forward_data.cases(k,s,t)[1]
    earlier = {j:{n:p[0] for n,p,_ in transfer_check.inputs(k,j,s)} for j in range(3,t)}
    return np.array([[earlier[j][n] for j in range(3,t)]+list(pair)
                     for n,pair,_ in transfer_check.inputs(k,t,s)])


def moves(a):
    return np.diff(a[:,:,:2],axis=1)/(-np.diff(a[:,:,2:],axis=1))


def calls(bank,history,ref,t):
    p = history[:,-1,:2]
    q = bank[:,t-2,:2]
    v = ref[:,:2]-p
    u = unit(bank[:,t-1,:2]-q)
    d = norm(p[:,None]-q)**2
    w = np.exp(-.5*(d-d.min(1,keepdims=True))/55**2)
    delta = moves(history)[:,None]-moves(bank[:,:t-1])
    def vote(weights):
        return weights@u/(.1+weights.sum(1,keepdims=True))
    yield ref
    for scale in (.5,1.):
        similarity = np.exp(-.5*(norm(delta)/scale)**2)
        base = w if t==3 else w*similarity[:,:,-1]
        change = vote(w*similarity.prod(2))-vote(base)
        for gain in (.5,-.5):
            yield np.c_[p+norm(v)[:,None]*unit(unit(v)+gain*change),ref[:,2]]


def evaluate(k,t,s):
    x = prefixes(k,t,s)
    rows = []
    for b,pair,y,z,_ in ladder.phase.batches(k,t,s):
        a = x[len(rows):len(rows)+len(y)]
        np.testing.assert_allclose(a[:,-2:],pair)
        ref = next(c for i,c in enumerate(ladder.phase.options(b,pair,z,t)) if i==ladder.INDEX[k,t])
        rows.extend(np.column_stack([score(c,y) for c in calls(b,a,ref,t)]))
    assert len(rows)==len(x)
    return np.vstack(rows)


if __name__=="__main__":
    for k,t in ladder.INDEX:
        train=np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
        i=int(train.mean(0).argmax())
        first,second,hand=[evaluate(k,t,s) for s in ladder.TEST]
        public=np.vstack([first,second])
        mixed=np.vstack([evaluate(k,t,"S30S1"),train,public])
        print(k,t,i, "dev", (train.mean(0)*100).round(3),flush=True)
        for a in (mixed,public,hand):
            print(ladder.summary(a[:,0]),ladder.summary(a[:,i]),ladder.phase.guard(a,i),flush=True)
