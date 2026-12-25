"""Retrospective measurements only; never uses future information to forecast."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata


def hit_closer(short,truth,xy):
    """Per match and ring, probability hit ranks closer than miss; ties half."""
    h=norm(short-truth[:,None,:,:2])<=truth[:,None,:,2]
    ranks=rankdata(-cKDTree(xy).query(short)[0],axis=1)
    count=h.sum(1)
    size=short.shape[1]
    prob=((ranks*h).sum(1)-count*(count+1)/2)/(count*(size-count)).clip(1)
    return np.where((count>0)&(count<size),prob,np.nan)

CONFIG={'WE':(90112,30000,45000),'SP':(102400,35000,45000),'ED':(86016,30000,40000)}
norm=lambda a:np.linalg.norm(a,axis=-1)


def quantiles(kind,u,m):
    if kind=='linear': return m+(1-m)*u
    if kind=='edge': return m+(1-m)*np.sqrt(u)
    if kind=='distributed': return np.sqrt(m+(1-m)*u)
    raise ValueError(kind)


def distances(k,p,t):
    width,lo,hi=CONFIG[k]
    a,b=p[:,t-1],p[:,t]
    budget=a[:,2]-b[:,2]
    ratio=norm(b[:,:2]-a[:,:2])/budget
    reach=(norm(b[:,:2]-677.5)+a[:,2])*width/1355
    floor=np.clip((reach-lo)/(hi-lo),0,1)
    legacy=np.clip((reach-30000)/10000,0,1)
    rules=[('linear',0),('edge',0),('distributed',0),
           ('linear',.5),('edge',.5),('distributed',.5),
           ('linear',floor),('edge',floor),('distributed',floor),('distributed',legacy)]
    for name,(kind,m) in zip(['linear0','edge0','distributed0','linear50','edge50','distributed50',
                              'linearMap','edgeMap','distributedMap','distributedLegacy'],rules):
        m=np.broadcast_to(m,len(p))
        q=quantiles(kind,(np.arange(1000)+.5)/1000,m[:,None])
        low=quantiles(kind,0,m)
        yield name,dict(observed90=ratio>=.9,expected90=(q>=.9).mean(1),
                        observed_ratio=ratio,expected_ratio=q.mean(1),
                        floor_violation=(low-ratio)*budget>3,
                        mean_squared_error90=((ratio>=.9)-(q>=.9).mean(1))**2,
                        forced=m==1)


def alternatives(p,t,mask):
    x=p[:,t,:2]
    parent=p[:,t-1,:2] if t else np.full_like(x,677.5)
    v=x-parent
    theta=np.arange(1,360)*np.pi/180
    alt=parent[:,None]+v[:,None]*np.cos(theta)[None,:,None]+v[:,None,::-1]*[-1,1]*np.sin(theta)[None,:,None]
    pts=np.concatenate([x[:,None],alt],1)
    def sample(z):
        return map_coordinates(mask.astype(float),np.moveaxis(z[...,::-1],-1,0),order=0,cval=1)
    angles=np.arange(24)*np.pi/12
    rays=np.stack([np.cos(angles),np.sin(angles)],1)
    penalty=abs(norm(pts-677.5)-norm(x-677.5)[:,None])/100
    blocked=sample(pts)
    penalty+=100*abs(blocked-blocked[:,:1])
    for f in (.5,1):
        cover=sample(pts[:,:,None]+rays*p[:,t,2,None,None,None]*f).mean(-1)
        penalty+=10*abs(cover-cover[:,:1])
    ids=np.argsort(penalty[:,1:],axis=1,kind='stable')[:,:36]
    return x,alt[np.arange(len(x))[:,None],ids],alt


def spatial(p,t,mask,trees):
    x,matched,allrot=alternatives(p,t,mask)
    for name,tree in trees.items():
        a=tree.query(x)[0]
        b=tree.query(matched)[0].mean(1)
        c=tree.query(allrot)[0].mean(1)
        density=lambda z:tree.query_ball_point(z,5,return_length=True)
        yield name,dict(real=a,rotated=c,matched=b,gap=b-a,within1=a<=1,
                        matched1=(tree.query(matched)[0]<=1).mean(1),
                        density5=density(x),density5_matched=density(matched).mean(1))
