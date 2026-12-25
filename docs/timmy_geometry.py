"""Six interpretations, not a transcription of the video. N x 5 x (x,y,r)."""
import numpy as np
from itertools import product
import future_space as fs
from contact_test import choose

names = ['edge','equal','parallel','tangent','intersection','combined']


def norm(a):
    return np.linalg.norm(a,axis=-1)


def unit(a):
    return a/np.maximum(norm(a)[...,None],1e-9)


def features(paths,field):
    a,b,c = (paths[:,j:j+3] for j in range(3))
    axis = paths[:,0:1,:2]-677.5
    u = unit(axis)
    edge = 677.5+677.5*u/np.maximum(abs(u).max(-1,keepdims=True),1e-9)
    prev = b[...,:2]-a[...,:2]
    step = c[...,:2]-b[...,:2]
    budget = (b[...,2]-c[...,2]).clip(1e-9)
    q = step/budget[...,None]
    advance = (q*unit(edge-b[...,:2])).sum(-1)
    same = -abs(norm(q)-np.minimum(1,norm(prev)/budget))
    # Perpendicular distance to line through b parallel to map-center -> R1.
    off = q[...,0]*u[...,1]-q[...,1]*u[...,0]
    # Tangent to the reachable-center disk on the incoming side.
    gap = (q*unit(prev)).sum(-1)-1
    valid = norm(axis)>0
    moving = norm(prev)>0
    cross = -np.hypot(off,gap)*(valid & moving)
    geom = np.stack([advance*valid,same,-abs(off)*valid,-abs(gap)*moving,cross],-1)
    future = fs.features(paths,field)[...,3].copy()
    future[:,1:] = 0
    return np.concatenate([geom,(cross+future)[...,None],future[...,None]],-1)


def scores(h,p,field):
    paths = np.concatenate([np.repeat(h[:,None],50,axis=1),p],2)
    return features(paths.reshape(-1,5,3),field).reshape(-1,50,3,7)


def tune(raw,sig,hits,means):
    def objective(w):
        j = choose(raw,sig,w)
        i = np.arange(len(j))
        return hits[i,j].sum(),means[i,j].mean(),-sum(map(abs,w[1:]))
    return max(product(range(6), *([[0,.25,-.25,.75,-.75]]*3)),key=objective)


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
