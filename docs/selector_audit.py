"""Forensics on precomputed N x 50 path panels. No fitting here."""
import numpy as np
from scipy.stats import rankdata
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def norm(x): return np.linalg.norm(x,axis=-1)
def unit(x): return x/norm(x)[...,None].clip(1e-8)
def ranks(x): return (rankdata(x,axis=1)-25.5)/25

groups={'forward':[0,1,2,3],'joint':[4,6],'reconstruction':[5,7,18],
        'density':[8,9],'reach':[10],'free':[11,12,13],'valid':[14],
        'history':[15,16,17],'stage':[19,20,21],
        'travel':[22,23,24],'inward':[25,26,27],'turn':[28,29,30]}

def evidence(h,p,F,w,xy,z,bank):
    q=p[...,:2]
    u=h[:,None,0,:2]-677.5
    v=h[:,None,1,:2]-h[:,None,0,:2]
    d=q-h[:,None,None,1,:2]
    radial=norm(q-677.5)
    reach=h[:,None,None,1,2]-p[...,2]
    gap=1-norm(v)/(h[:,None,0,2]-h[:,None,1,2])
    referr=cdist(h[:,:,:2].reshape(len(h),4),bank[:,:2,:2].reshape(len(bank),4))
    assert referr.min()>0
    near=bank[np.argsort(referr)[:,:8]]
    steps=near[:,:,2:,:2]-near[:,:,1:2,:2]
    dist=norm(d[:,:,None]-steps[:,None])/p[:,:,None,:,2]
    td,idx=cKDTree(xy).query(q,8)
    data=dict(raw=F@w,sector=(unit(q-677.5)*unit(u)[:,:,None]).sum(-1).mean(2),
              continuation=(unit(d)*unit(v)[:,:,None]).sum(-1).mean(2),
              sideways=-abs((d*unit(v)[...,::-1][:,:,None]*[1,-1]).sum(-1)/reach).mean(2),
              edge=-abs(norm(d)/reach-(1-gap[:,:,None])).mean(2),
              local=np.exp(-dist**2/2).mean((2,3)),spl=-td[...,0].mean(2),
              flat=-np.ptp(z[idx],axis=3).mean(2),height=z[idx[...,0]].mean(2),
              outside=(radial[:,:,2]-norm(h[:,None,1,:2]-677.5)),
              close=-norm(d[:,:,2]),agreement=F[:,:,3],support=F[:,:,4],
              fit=F[:,:,5],density=F[:,:,8],free=F[:,:,11:14].mean(2),
              valid=F[:,:,14],history=F[:,:,15:18].mean(2),
              travel=F[:,:,22:25].mean(2),inward=F[:,:,25:28].mean(2),
              turn=F[:,:,28:31].mean(2))
    return {name:ranks(x) for name,x in data.items()}

def audit(F,w,hits,io,current,ev):
    score=F@w
    i=np.arange(len(F))
    win=score.argmax(1)
    target=hits[:,:50]
    avail=target.any(1)
    best=(target*2+io[:,:50]).argmax(1)
    assert np.array_equal(target[i,best],avail)
    a=hits[i,current]
    rank=np.where(target,rankdata(-score,axis=1,method='ordinal'),51).min(1)
    out=dict(available=avail,current=a,raw=target[i,win],fallback=current==50,
             best_rank=rank,chosen_iou=io[i,current],best_iou=io[i,best],
             oracle_iou=io[:,:50].max(1),chosen_minus_best=score[i,win]-score[i,best])
    parts={}
    for name,cols in groups.items():
        value=F[:,:,cols]@w[cols]
        alt=(score-value).argmax(1)
        parts[name]=(value[i,win]-value[i,best],target[i,alt].astype(int)-target[i,win])
    assert np.allclose(sum(x[0] for x in parts.values()),out['chosen_minus_best'])
    for name,x in ev.items():
        parts['proxy_'+name]=(x[i,win]-x[i,best],target[i,x.argmax(1)].astype(int)-target[i,win])
    return out,parts

def neighbors(h,y,bank):
    d=cdist(h[:,:,:2].reshape(len(h),4),bank[:,:2,:2].reshape(len(bank),4))
    match=bank[d.argmin(1)]
    return norm(h[:,:,:2]-match[:,:2,:2]).max(1),norm(y[...,:2]-match[:,2:,:2])/(y[...,2]+match[:,2:,2])
