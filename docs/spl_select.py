"""Fixed rules. p: N x 50 x 3 x (x,y,r); h: N x 2 x 3. Lower is better."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from spl_edge import CONFIG,norm

def features(xy,z,mask):
    tree=cKDTree(xy)
    d,j=tree.query(xy,9)
    relief=np.ptp(z[j],axis=1)
    density=tree.query_ball_point(xy,10,return_length=True)
    x,y=np.rint(xy).astype(int).T
    blocked=mask[y.clip(0,1354),x.clip(0,1354)] | (np.abs(xy-677).max(1)>677)
    return np.stack([z,relief,density,blocked,norm(xy-677.5)],1)

def shuffle_index(f):
    bins=np.stack([np.searchsorted(np.quantile(v,[.25,.5,.75]),v) for v in f.T],1)
    bins[:,3]=f[:,3]
    _,group=np.unique(bins,axis=0,return_inverse=True)
    return group.ravel()

def shuffled(group,zero,rng):
    order=np.argsort(group,kind='stable')
    dest=np.lexsort((rng.random(len(group)),group))
    return dest[zero[order]]

def risks(k,h,p,xy,zero):
    loc=p[...,:2]
    dz=cKDTree(xy[zero]).query(loc)[0]
    da=cKDTree(xy).query(loc)[0]
    width,lo,hi=CONFIG[k]
    parent=np.concatenate([np.broadcast_to(h[:,None,1:2],p[:,:,:1].shape),p[:,:,:2]],2)
    budget=parent[...,2]-p[...,2]
    travel=norm(loc-parent[...,:2])/budget
    m=np.clip(((norm(loc-677.5)+parent[...,2])*width/1355-lo)/(hi-lo),0,1)
    # Absolute distance to conditional median under distributed reverse expansion.
    rev=abs(travel-np.sqrt((1+m)/2))
    rank=lambda x:rankdata(x,axis=1).mean(2)
    return dict(allPoints=rank(da),zero=rank(dz),zeroEnd=dz[:,:,2],
                reverse=rank(rev),combined=rank(dz)+rank(rev),
                endReverse=rankdata(dz[:,:,2],axis=1)+rank(rev))

def pair(h,d):
    count=h.sum(1)
    den=count*(h.shape[1]-count)
    r=rankdata(-d,axis=1)
    return np.where(den,((h*r).sum(1)-count*(count+1)/2)/den.clip(1),np.nan)
