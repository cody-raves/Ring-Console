"""Fixed descriptive checks, 1355-grid paths. No fitting or predictor changes."""
import numpy as np
from scipy.stats import hypergeom
from scipy.spatial.distance import cdist

norm=lambda v:np.linalg.norm(v,axis=-1)


def fingerprints(p,t,grid):
    a,b=p[:,t-1],p[:,t]
    v=b[:,:2]-a[:,:2]
    d=norm(v)
    gap=a[:,2]-b[:,2]-d
    ratio=d/(a[:,2]-b[:,2])
    angle=np.arctan2(v[:,1],v[:,0])
    # Compare absolute 15-degree alignment to isotropic directions at observed lengths.
    def close(theta):
        return np.abs(np.angle(np.exp(24j*theta)))<=np.deg2rad(24)
    rng=np.random.default_rng(781+t)
    theta=rng.uniform(-np.pi,np.pi,(2000,len(p)))
    x,y=[np.rint(f(theta)*d/grid) for f in (np.cos,np.sin)]
    null=close(np.arctan2(y,x)).mean(1)
    # Independent bounded perturbations to measured endpoints and radii.
    jitter=rng.uniform(-1,1,(500,len(p),2,3))+np.stack([a,b],1)
    delta=jitter[:,:,1]-jitter[:,:,0]
    noisy=-delta[:,:,2]-norm(delta[:,:,:2])
    def repeats(arr):
        counts=np.unique(arr,axis=0,return_counts=True)[1]
        return int((counts*(counts-1)//2).sum())
    if grid==1.1122231:
        matrix=np.array([[grid,2.6599771e-05],[-2.6599771e-05,grid]])
        xy=(b[:,:2]-[-870.558077,71.9877084])@np.linalg.inv(matrix).T-[782.5,-65.5]
    else:
        xy=b[:,:2]/grid
    def radius_check(r):
        if len(np.unique(r))!=2 or min(np.unique(r,return_counts=True)[1])<5:
            return (np.nan,np.nan)
        high=r==r.max()
        def diff(z):return z[...,high].mean(-1)-z[...,~high].mean(-1)
        observed=diff(d)
        rnd=diff(rng.permuted(np.tile(d,(2000,1)),axis=1))
        return observed,(1+(abs(rnd)>=abs(observed)).sum())/2001
    dr,pr=radius_check(p[:,0,2])
    ds,ps=radius_check(p[:,1,2])
    return dict(n=len(p),median_travel_pct=np.median(ratio)*100,
        travel90_pct=100*(ratio>=.9).mean(),gap3_pct=100*(abs(gap)<=3).mean(),
        overrun_pct=100*(gap<0).mean(),over3=int((gap< -3).sum()),
        grid_pct=100*(abs(xy-np.rint(xy))*grid<.01).mean(),
        R1_radius_diff=dr,R1_perm_p=pr,R2_radius_diff=ds,R2_perm_p=ps,
        radii=len(np.unique(b[:,2])),radius_span=np.ptp(b[:,2]),
        center_pairs=repeats(b[:,:2]),vector_pairs=repeats(v.round(2)),
        angle_pct=100*close(angle).mean(),null_pct=100*null.mean(),
        null_low=100*np.percentile(null,2.5),null_high=100*np.percentile(null,97.5),
        contact_flip_pct=100*((abs(noisy)<=3)!=(abs(gap)<=3)).mean(),
        angle_flip_pct=100*(close(np.arctan2(delta[:,:,1],delta[:,:,0]))!=close(angle)).mean())


def neighbors(p,bank,t):
    # Same-map nearest opening, no downstream coordinates in matching.
    dist=cdist(p[:,:2,:2].reshape(len(p),4),bank[:,:2,:2].reshape(len(bank),4))/np.sqrt(2)
    i=dist.argmin(1)
    miss=norm(p[:,t,:2]-bank[i,t,:2])
    radii=p[:,t,2]+bank[i,t,2]
    change=np.any(np.rint(p[:,:2,2]*100)!=np.rint(bank[i,:2,2]*100),axis=1)
    def med(a):return np.median(a) if len(a) else np.nan
    shifted=norm(p[:,t,:2]-p[:,1,:2]-bank[i,t,:2]+bank[i,1,:2])
    near=dist.min(1)<=25
    v=np.diff(p[:,:,:2],axis=1)
    z=np.diff(bank[:,:,:2],axis=1)
    def signature(w):
        angle=np.arctan2(w[:,:,1],w[:,:,0])
        return np.stack([np.rint(norm(w)),np.rint(np.rad2deg(angle)/5)%72],2)
    def repeated(x,y):
        return int(np.any((x[:,None]==y[None]).all(axis=tuple(range(2,x.ndim+1))),axis=1).sum())
    return dict(n=len(p),bank=len(bank),median_opening=med(dist.min(1)),median_miss=med(miss),
        exact_openings=int((dist.min(1)<1e-6).sum()),near_shift_disjoint=int(((shifted>radii)&near).sum()),
        near_shift_median=med(shifted[near]),anchor_repeat=repeated(p[:,t,:2],bank[:,t,:2]),
        chain_repeat=repeated(signature(v[:,:t]),signature(z[:,:t])),
        incompatible=int((miss>radii).sum()),same_radii=int((~change).sum()),
        same_median=med(miss[~change]),different_median=med(miss[change]),
        within25=int((dist.min(1)<=25).sum()),within25_incompatible=int(((dist.min(1)<=25)&(miss>radii)).sum()),
        within50=int((dist.min(1)<=50).sum()),within50_incompatible=int(((dist.min(1)<=50)&(miss>radii)).sum()))


def coverage(pool,short,truth,indices):
    def hits(x):
        h=norm(x-truth[:,:2])<=truth[:,2]
        return np.column_stack([h,h.all(1)])
    full=hits(pool)
    top=hits(short)
    assert not np.any(top.any(0)&~full.any(0))
    random50=hypergeom.sf(0,len(full),full.sum(0),50)
    return dict(pool=full.any(0),random50=random50,top50=top.any(0),uniform50=top.mean(0),
                **{key:top[j] for key,j in indices.items()})
