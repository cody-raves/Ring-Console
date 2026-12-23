"""Learn match similarity from historical one-step transfer overlap."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import contact_turn as ct
else:
    import contact_turn as ct


def features(x,q):
    p = x[:,1,:2]
    a = p-x[:,0,:2]
    b = q[:,1,:2]-q[:,0,:2]
    offset = p[:,None]-q[:,1,:2]
    d = norm(offset)
    sep = norm(x[:,None,0,:2]-q[:,0,:2])
    turn = norm(unit(a)[:,None]-unit(b))
    gap = abs(norm(a)[:,None]-norm(b))
    along = abs((unit(offset)*(unit(a)[:,None]+unit(b))).sum(2))/2
    return d,np.stack([np.ones_like(d),np.log1p(d/10),np.minimum(d/100,1),
        np.log1p(sep/20),turn,gap/50,along,turn*along,along*d/100,
        np.exp(-d/30)*turn,np.exp(-d/30)*gap/50],2)


def fit(b,t):
    x = b[:,t-3:t-1]
    travel = (b[:,t-1,:2]-x[:,1,:2])/(x[:,1,2:]-b[:,t-1,2:])
    d,f = features(x,x)
    i,j = np.where(np.triu(d<150,1))
    scale = np.median((x[:,1,2]-b[:,t-1,2])/b[:,t-1,2])
    u = np.clip(norm(travel[i]-travel[j])*scale/2,0,1)
    area = np.arccos(u)-u*np.sqrt(1-u*u)
    y = area/(np.pi-area)
    a = f[i,j]
    weight = np.exp(-d[i,j]/50)
    ridge = np.eye(a.shape[1])*3
    ridge[0,0] = 0
    coef = np.linalg.solve((a.T*weight)@a+ridge,a.T@(weight*y))
    return x,travel,coef


def calls(model,x,z):
    q,v,coef = model
    d,f = features(x,q)
    p = x[:,1,:2]
    r = x[:,1,2:]-z[:,2:]
    ref = (z[:,:2]-p)/r
    yield z
    for temperature in (.06,.15):
        base = -.5*(d/55)**2
        def vote(logits):
            w = np.exp(logits-logits.max(1,keepdims=True))
            return w@v/w.sum(1,keepdims=True)
        # Subtract the same location-only vote to isolate the effect of reranking.
        loc = base+(f[:,:,:3]@coef[:3])/temperature
        delta = vote(base+(f@coef)/temperature)-vote(loc)
        for strength in (.25,.75):
            move = ref+strength*delta
            out = np.c_[p+r*move/np.maximum(1,norm(move)[:,None]),z[:,2]]
            assert np.all(norm(out[:,:2]-p)<=r[:,0]+1e-5)
            yield out
    # Follow-up: only intervene if the highest ranked donor changes.
    first = (base+(f[:,:,:3]@coef[:3])/.15).argmax(1)
    second = (base+(f@coef)/.15).argmax(1)
    delta = v[second]-v[first]
    move = ref+.25*delta
    yield np.c_[p+r*move/np.maximum(1,norm(move)[:,None]),z[:,2]]


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,t,x,s)
        else:
            z = list(ct.ladder.phase.options(b,x,z,t))[ct.ladder.INDEX[k,t]]
        rows.append(ct.fresh_local.scores(np.stack(list(calls(fit(b,t),x,z)),1),y))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:5].mean(0).argmax()
    hand = evaluate(k,t,'gameplay')
    test = np.vstack([evaluate(k,t,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,t,'S30S1'),dev,test])
    print(k,t,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[ct.ladder.summary(a[:,i]) for i in (0,j,5)],
              np.round(100*a.mean(0),3),flush=True)


if __name__=='__main__':
    for key in ct.ladder.INDEX:
        run(*key)
