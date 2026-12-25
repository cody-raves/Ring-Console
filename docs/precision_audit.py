"""Read-only historical diagnostics. All positions in 1355-panel pixels."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

def norm(v): return np.linalg.norm(v,axis=-1)
def hit(q,y): return norm(q[...,:2]-y[...,:2])<=y[...,2]

def perturb(v,y):
    ref=v[:,0]
    base=hit(ref,y)
    for label,ids in dict(half=[1,2],one=[3,4],three=[5,6],rounded=[7],radius=[8]).items():
        pred=v[:,ids]
        delta=norm(pred[:,:,:2]-ref[:,None,:2])
        noisy=hit(pred,y[:,None])
        yield label,dict(base=base,perturbed=noisy.mean(1),flips=(noisy!=base[:,None]).mean(1),
                         mean_px=delta.mean(1),over10=(delta>10).mean(1),
                         label_fragile=abs(norm(ref[:,:2]-y[:,:2])-y[:,2])<=1)

def prefix(p,bank,t):
    # Match all visible centers, not radii, against earlier-season paths.
    d=cdist(p[:,:t,:2].reshape(len(p),-1),bank[:,:t,:2].reshape(len(bank),-1))
    other=bank[d.argmin(1)]
    maxdiff=norm(other[:,:t,:2]-p[:,:t,:2]).max(1)
    disjoint=norm(other[:,t,:2]-p[:,t,:2])>other[:,t,2]+p[:,t,2]
    return dict(exact=(p[:,:t]==other[:,:t]).all((1,2)),within5=maxdiff<=5,
                within10=maxdiff<=10,within25=maxdiff<=25,
                disjoint25=disjoint&(maxdiff<=25),median_gap=maxdiff,
                neighbor_error=norm(other[:,t,:2]-p[:,t,:2]))

def ambiguity(q,y,t):
    # Same frozen candidates; no new generation. Reveal one previous center at a time.
    for count in range(t+1):
        ok=hit(q[:,:,:count],y[:,None,:count]).all(2)
        xy=q[:,:,t,:2]
        width=2*q[:,0,t,2]
        cells=np.floor((xy-677.5)/width[:,None,None]+.5)
        groups=np.array([len(np.unique(c[a],axis=0)) for c,a in zip(cells,ok)])
        good=hit(q[:,:,t],y[:,None,t])&ok
        yield count,dict(nonempty=ok.any(1),paths=ok.sum(1),cells=groups,
                         possible=good.any(1),random=good.sum(1)/ok.sum(1).clip(1))

def hidden(q,y,xy,z):
    # AUC: higher feature on hits than misses, equal match weighting.
    from scipy.stats import rankdata
    d,ix=cKDTree(xy).query(q[...,:2],8)
    features=dict(near=-d[...,0],flat=-np.ptp(z[ix],axis=-1),
                  elevation=z[ix[...,0]],dense=-d.mean(-1))
    h=hit(q,y[:,None]); n=h.sum(1); den=n*(50-n)
    for name,x in features.items():
        ratio=((rankdata(x,axis=1)*h).sum(1)-n*(n+1)/2)/den.clip(1)
        yield name,np.where(den,ratio,np.nan)
