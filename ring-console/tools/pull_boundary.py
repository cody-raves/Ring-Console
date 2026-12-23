"""Local two-mode boundary versus majority vote, private one-step replay."""
import numpy as np
from replay import forward_data
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def twins(k,t):
    a = forward_data.full(k)[0]
    i,j = np.triu_indices(len(a),1)
    d = norm(a[i,:,:2]-a[j,:,:2])
    for limit in (10,20):
        close = d[:,t-2]<limit
        both = close & (d[:,t-3]<limit)
        print(k,t,limit,"parent / both / outcomes >30px / max",sum(close),sum(both),
              sum(both & (d[:,t-1]>30)),round(d[both,t-1].max(),2))


def options(bank,x,z,t):
    p = x[:,1,:2]
    q = bank[:,t-2,:2]
    move = bank[:,t-1,:2]-q
    incoming = unit(q-bank[:,t-3,:2])
    direction = unit(move)
    previous = unit(p-x[:,0,:2])
    v = z[:,:2]-p
    yield z
    d = norm(p[:,None]-q)
    ids = np.argsort(d,axis=1,kind="stable")[:,:12]
    vec = direction[ids]
    offset = (q[ids]-p[:,None])/55
    w = np.exp(-.5*norm(offset)**2)*(norm(move[ids])>3)
    # Seed the groups on the nearest heading and its opposite.
    axis = vec[:,0]
    for _ in range(6):
        positive = (vec*axis[:,None]).sum(2)>=0
        weights = w[:,:,None]*np.stack([positive,~positive],axis=2)
        counts = weights.sum(1)
        means = np.einsum("nkg,nkd->ngd",weights,vec)/np.maximum(counts[:,:,None],1e-9)
        axis = unit(means[:,0])-unit(means[:,1])
    valid = ((counts.min(1)>.8)&(norm(means).min(1)>.75)&(norm(axis)>1.4))
    # Weighted ridge discriminant. Intercept estimates class at the query.
    for features in (None,offset,np.concatenate([offset,incoming[ids]-previous[:,None]],2)):
        labels = np.where(positive,1.,-1.)
        if features is None:
            margin = (w*labels).sum(1)/np.maximum(w.sum(1),1e-9)
        else:
            a = np.concatenate([np.ones((*w.shape,1)),features],2)
            left = (a*w[:,:,None]).transpose(0,2,1)
            penalty = np.eye(a.shape[2])*.4
            penalty[0,0] = 1e-6
            margin = np.linalg.solve(left@a+penalty,left@labels[:,:,None])[:,0,0]
        target = unit(means[np.arange(len(x)),(margin<0).astype(int)])
        for amount in (.25,1.):
            step = unit((1-amount)*unit(v)+amount*target)*norm(v)[:,None]
            active = valid & (abs(margin)>.3)
            out = z.copy()
            out[active,:2] = (p+step)[active]
            np.testing.assert_allclose(norm(out[:,:2]-p),norm(v),atol=1e-6)
            yield out


def evaluate(k,t,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = next(c for i,c in enumerate(ladder.phase.options(bank,x,z,t))
                   if i==ladder.INDEX[k,t])
        rows.append(np.column_stack([score(c,y) for c in options(bank,x,ref,t)]))
    return np.vstack(rows)


def run(k,t):
    twins(k,t)
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    choice = 3+int(dev.mean(0)[3:].argmax())
    print(k,t,choice,"dev",(dev.mean(0)*100).round(3))
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for name,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        diff = a[:,choice]-a[:,0]
        print(name,*[ladder.summary(a[:,j]) for j in (0,1+(choice-1)%2,choice)],
              "wins/losses",sum(diff>1e-7),sum(diff< -1e-7),flush=True)


def stress(k,t,choice,options=options,evaluate=evaluate):
    from replay import combined_field, transfer_field, marker_check
    rng = np.random.default_rng(8506)
    sets = []
    for s in ladder.TEST:
        bank = np.vstack(transfer_field.banks(k,s))
        _,x,y = marker_check.cases(k,t,s)
        q = np.tile(x,(17,1,1))
        q[len(x):] += rng.normal(size=q[len(x):].shape)*[2,2,1]
        truth = np.tile(y,(17,1))
        z = combined_field.predict(k,t,q,s)
        calls = list(options(bank,q,z,t))
        a = np.stack([score(calls[j],truth).reshape(17,len(x)) for j in (0,choice)],axis=-1)
        np.testing.assert_allclose(a[0],evaluate(k,t,s)[:,[0,choice]])
        sets.append(a)
    for name,a in zip((*ladder.TEST,"S31"),[*sets,np.concatenate(sets[:2],axis=1)]):
        old,new = a[1:].transpose(2,0,1)
        d = 100*(new-old).mean(1)
        paired = a[0,:,1]-a[0,:,0]
        ci = np.percentile(rng.choice(paired,(5000,len(paired))).mean(1)*100,[2.5,97.5])
        print(k,t,choice,name,"interval",ci.round(3),"noise",round(d.mean(),3),
              "wins/hit nonloss/severe nonloss",sum(d>0),
              sum((new>=.8).sum(1)>=(old>=.8).sum(1)),
              sum((new<.3).sum(1)<=(old<.3).sum(1)))


if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
    stress("WE",4,5)
    stress("SP",5,3)
    stress("SP",5,1)
