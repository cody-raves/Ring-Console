"""Rerank a frozen N x 50 list; never substitute observed downstream centers."""
import numpy as np
import timmy_geometry as tg

names = ['fixed','rolling','incoming','repeatTurn','mirrorTurn','future3']


def features(paths,field):
    vectors = np.diff(paths[:,:,:2],axis=1,prepend=np.full((len(paths),1,2),677.5))
    a,b,v = (vectors[:,j:j+3] for j in range(3))
    budget = paths[:,1:4,2]-paths[:,2:,2]
    assert (budget>0).all()
    q = v/budget[...,None]
    def parallel(axis):
        u = tg.unit(axis)
        return -abs(q[...,0]*u[...,1]-q[...,1]*u[...,0])
    # Rotating the incoming direction by the last signed turn, or its negative.
    x,y = tg.unit(a),tg.unit(b)
    cosine = (x*y).sum(-1,keepdims=True)
    sine = x[...,0:1]*y[...,1:]-x[...,1:]*y[...,0:1]
    perp = y[...,::-1]*[-1,1]
    def turn(sign):
        return ((cosine*y+sign*sine*perp)*q).sum(-1)
    prior = tg.features(paths,field)
    assert np.allclose(prior[...,2],parallel(a[:,:1]))
    return np.stack([prior[...,2],parallel(a),parallel(b),turn(1),turn(-1),prior[...,6]],-1)


def scores(h,p,field):
    paths = np.concatenate([np.repeat(h[:,None],50,axis=1),p],2)
    return features(paths.reshape(-1,5,3),field).reshape(-1,50,3,6)


def choose(raw,sig,spec):
    if spec == 'cut':
        rank = np.argsort(-sig[...,1].sum(2),axis=1,kind='stable')
        return np.take_along_axis(rank[:,:25],np.take_along_axis(
            raw,rank[:,:25],axis=1).argmax(1)[:,None],axis=1).ravel()
    value = raw/np.maximum(raw.std(1,keepdims=True),1e-9)
    for j,k,w in spec:
        value = value+w*sig[:,:,j,k]
    return value.argmax(1)


def tune(raw,sig,h,io):
    result = []
    for j in range(3):
        def key(term):
            i = np.arange(len(raw))
            idx = choose(raw,sig,[term])
            return h[i,idx,j].sum(),io[i,idx,j].mean(),-abs(term[2])
        result.append(max(([j,k,w] for k in range(5) for w in [0,.25,-.25,.75,-.75]),key=key))
    return result


def specs(tuned):
    return dict(fixed=[[j,0,.5] for j in range(3)],future3=[[0,5,.5]],
                only3=[[0,0,.5]],rolling=[[j,1,.5] for j in range(3)],
                decay=[[j,1,.5/2**j] for j in range(3)],blend=[[0,0,.5],[0,5,.5]],
                tuned=tuned,eliminate='cut',
                incoming=[[j,2,.5] for j in range(3)],
                repeatTurn=[[j,3,.5] for j in range(3)],
                mirrorTurn=[[j,4,.5] for j in range(3)])


def controls(paths,field):
    actual = features(paths,field)
    alt = np.zeros_like(actual)
    for j in range(3):
        pivot = paths[:,j+1:j+2,:2]
        delta = paths[:,j+2:,:2]-pivot
        for _ in range(3):
            delta = delta[...,::-1]*[-1,1]
            other = paths.copy()
            other[:,j+2:,:2] = pivot+delta
            alt[:,j] += features(other,field)[:,j]/3
    return np.stack([actual,alt],-1)
