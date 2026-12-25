"""Fixed Raven-inspired selection. 1355 px map; input circles x,y,r.
Only S30 Public reference rows, visible R1–2, frozen proposals and map layers.
"""
import numpy as np
from scipy.stats import rankdata
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

def norm(x):
    return np.linalg.norm(x,axis=-1)

def gap(h):
    return 1-norm(h[:,1,:2]-h[:,0,:2])/(h[:,0,2]-h[:,1,2])

def intervals(ref,h):
    # Fixed gap quartiles. No validation rows in reference.
    cuts=np.quantile(gap(ref),[.25,.5,.75])
    bins=np.searchsorted(cuts,gap(ref))
    targets=norm(ref[:,4,:2]-677.5)
    stats=np.array([np.quantile(targets[bins==j],[.1,.5,.9]) for j in range(4)])
    return stats[np.searchsorted(cuts,gap(h))]

def select(ref,h,p,raw,blocked,zero_xy):
    assert p.shape==(len(h),50,3,3) and raw.shape==p.shape[:2]
    loc=p[...,:2]
    r=norm(loc-677.5)
    u=h[:,None,0,:2]-677.5
    angle=np.arctan2(abs(u[...,0]*(loc[:,:,2,1]-677.5)-u[...,1]*(loc[:,:,2,0]-677.5)),
                     (u*(loc[:,:,2]-677.5)).sum(-1))
    lo,mid,hi=intervals(ref,h).T
    err=abs(r[:,:,2]-mid[:,None])
    # R5 back to R2: compare reconstructed parent space to concentric expansion.
    prev=np.concatenate([np.broadcast_to(h[:,None,1:2],p[:,:,:1].shape),p[:,:,:2]],axis=2)
    theta=np.arange(48)*np.pi/24
    rays=np.stack([np.cos(theta),np.sin(theta)],1)
    offsets=(np.sqrt((np.arange(4)+.5)/4)[:,None,None]*rays).reshape(-1,2)
    def loss(c):
        pos=c[...,None,:]+prev[...,2,None,None]*offsets
        return map_coordinates(blocked.astype(float),np.moveaxis(pos[...,::-1],-1,0),order=0,cval=1).mean(-1)
    space=(loss(prev[...,:2])-loss(loc)).mean(2)
    cluster=-cKDTree(zero_xy).query(loc[:,:,2],k=8)[0].mean(2)
    sector=angle<=np.pi/4
    radial=(r[:,:,2]>=lo[:,None])&(r[:,:,2]<=hi[:,None])
    gate=sector&radial
    full=np.ones_like(gate)
    rk=lambda x:rankdata(x,axis=1)
    mix=rk(-raw)+rk(angle)+rk(err)+rk(space)+rk(-cluster)
    rules=dict(raw=(full,-raw),sector=(sector,-raw),gap=(full,err),
               terrain=(full,space),cluster=(full,-cluster),
               eliminate=(gate,-raw),combined=(gate,mix),soft=(full,mix),
               radialOnly=(radial,-raw))
    out={}
    for name,(keep,cost) in rules.items():
        assert np.isfinite(cost).all()
        active=np.where(keep.any(1)[:,None],keep,full)
        out[name]=(np.where(active,cost,np.inf).argmin(1),keep)
    return out
