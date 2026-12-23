"""Cross-source support for R3 options, private replay."""
import numpy as np
from replay.recent_heading import norm,score
if __package__:
    from . import diverse_pool as dp,contact_turn as ct
else:
    import diverse_pool as dp,contact_turn as ct


def options(b,x,z):
    calls,_ = dp.options(b,x,z)
    p = x[:,1,:2]
    room = x[:,1,2:]-z[:,2:]
    reach = norm(b[:,2,:2]-p[:,None])<=room+2
    n,i = np.where(reach)
    v = b[i,2,:2]-p[n]
    fixed = p[n]+v/np.maximum(1,norm(v)[:,None]/room[n])
    out = np.repeat(z[:,None],5+int(reach.sum(1).max()),1)
    out[:,:5] = calls
    out[n,4+reach.cumsum(1)[n,i],:2] = fixed
    assert np.all(norm(out[:,:,:2]-p[:,None])<=room+1e-5)
    return out


def support(b,x,calls):
    p = x[:,1,:2]
    room = x[:,1,2:]-calls[:,0,2:]
    # Require agreement between a fixed historical destination and the
    # translated movement from a different historical match.
    step = (b[:,2,:2]-b[:,1,:2])/(b[:,1,2:]-b[:,2,2:])
    fixed = norm(calls[:,:,None,:2]-b[:,2,:2])
    moved = norm(calls[:,:,None,:2]-(p[:,None]+room[:,None]*step)[:,None])
    parent = norm(p[:,None]-b[:,1,:2])
    delta = norm(calls[:,:,:2]-calls[:,:1,:2])
    for width in (15,35):
        a = np.exp(-.5*((fixed/width)**2+(parent[:,None]/100)**2))
        m = np.exp(-.5*((moved/width)**2+(parent[:,None]/45)**2))
        joint = a.sum(2)*m.sum(2)
        for value in (joint,joint-(a*m).sum(2)):
            idx = (np.log1p(np.maximum(value,0))-delta/100).argmax(1)
            best = calls[np.arange(len(x)),idx]
            for strength in (.25,1.):
                yield calls[:,0]+strength*(best-calls[:,0])


def bounded(b,x,z):
    calls = options(b,x,z)
    votes = list(support(b,x,calls))
    for i in (1,3):
        delta = votes[i]-z
        yield z+.25*np.where((norm(delta[:,:2])<=40)[:,None],delta,0)


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,3,x,s)
        calls = options(b,x,z)
        selected = np.stack([z,*support(b,x,calls)],1)
        values = ct.fresh_local.scores(selected,y)
        oracle = ct.fresh_local.scores(calls,y).max(1)
        extra = ct.fresh_local.scores(np.stack(list(bounded(b,x,z)),1),y)
        rows.append(np.c_[values,extra,oracle])
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in ct.ladder.phase.TRAIN])
    choices = [0]
    for group in ([1,2,5,6],[3,4,7,8]):
        choices.append(group[dev[:,group].mean(0).argmax()])
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    print(k,choices,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[ct.ladder.summary(a[:,i]) for i in [*choices,9,10,-1]],flush=True)


def stress(k):
    rng = np.random.default_rng(431)
    chunks = []
    for s in ct.ladder.TEST[:2]:
        b,x,y,_,_ = next(ct.ladder.phase.batches(k,3,s))
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        ref = ct.frame_shift.forecast(k,3,pairs,s)
        calls = np.stack([ref,*bounded(b,pairs,ref)],1)
        a = ct.fresh_local.scores(calls,np.tile(y,(9,1)))
        chunks.append(a.reshape(9,len(x),3))
        print(s,[ct.ladder.summary(v) for v in a[:len(x)].T])
    a = np.concatenate(chunks,axis=1)
    d = (a[:,:,1:]-a[:,:,:1])*100
    boot = rng.choice(d[0],size=(5000,a.shape[1]),axis=0).mean(1)
    print('CI',np.percentile(boot,[2.5,97.5],axis=0),'noise wins',
          (d[1:].mean(1)>0).sum(0),'noise gain',d[1:].mean((0,1)))


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
        stress(key)
