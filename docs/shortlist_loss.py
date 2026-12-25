"""Fixed counterfactuals. Inputs are frozen eligible paths, no outcome in lists()."""
import numpy as np
from scipy.stats import hypergeom
from scipy.spatial import cKDTree

def norm(a):return np.linalg.norm(a,axis=-1)

def lists(F,U,B,col,w,stages):
    # Original float32 output from double accumulation
    score=sum(F[:,j].astype(float)*v for j,v in zip(col,w)).astype('f')
    order=np.argsort(-score,kind='stable')
    def grid(v,width):
        xy=((v+1)*width/2).astype(int).clip(0,width-1)
        return xy[:,0]+width*xy[:,1]
    def reps(bins,sequence):
        return sequence[np.sort(np.unique(bins[sequence],return_index=True)[1])]
    first=reps(B[int(w[-2])],order)[:int(w[-1])]
    assert np.array_equal(first,stages[0][:len(first)])
    assert set(stages[0])==set(np.r_[first,order[~np.isin(order,first)][:50-len(first)]])
    out=dict(pool=np.arange(len(F)),**{'stage'+str(len(a)):a for a in stages})
    out['cellWinners']=first
    extended=np.r_[stages[0],order[~np.isin(order,stages[0])]]
    for n in [50,100,250,500]:
        out['score'+str(n)]=order[:n]
        if n>50:out['extend'+str(n)]=extended[:n]
    # round robin over spatial cells; retain score order within a layer
    def spread(v):
        cells=grid(v,12)
        ix=order
        seq=[]
        while len(seq)<500:
            batch=reps(cells,ix)
            seq.extend(batch)
            ix=ix[~np.isin(ix,batch)]
        return np.array(seq[:500])
    geo=spread(U[:,2])
    for n in [50,100,250,500]:out['spread'+str(n)]=geo[:n]
    # Fixed-budget rotating R3,R4,R5 lists by support, skip repeated path IDs.
    separate=[np.argsort(-F[:,i],kind='stable') for i in [2,3,4]]
    for t,a in enumerate(separate):out['onlyR'+str(t+3)]=a[:50]
    out['interleave']=np.array(list(dict.fromkeys(np.stack(separate,1).ravel()))[:50])
    out['union']=np.unique(np.stack(separate)[:,:50])
    out['equalUnionBudget']=extended[:len(out['union'])]
    out['central']=np.argsort(norm(U).mean(1))[:50]
    out['joint']=np.argsort(-F[:,0],kind='stable')[:50]
    assert all(len(ix)==len(np.unique(ix)) for ix in out.values())
    return out,order

def measure(P,r,y):
    d=norm(P-y[:,:2])
    a=d.clip(1e-9)
    b=y[:,2]
    def seg(u,v):return u*u*np.arccos(((a*a+u*u-v*v)/(2*a*u)).clip(-1,1))
    inter=seg(r,b)+seg(b,r)-.5*np.sqrt(((-a+r+b)*(a+r-b)*(a-r+b)*(a+r+b)).clip(0))
    iou=inter/(np.pi*(r*r+b*b)-inter)
    dr=d/b
    return np.c_[dr,dr.max(1)],np.c_[iou,iou.min(1)]

def summarize(out,d,io,U):
    a=[]
    radius=norm(U).mean(1)
    for name,ix in out.items():
        err=d[ix].min(0)
        overlap=io[ix].max(0)
        a.append(np.stack([np.full(4,len(ix)),err<=1,err<=.5,err<=.25,
                          overlap>=.5,overlap>=.8,err,overlap,
                          np.full(4,radius[ix].mean()),(d[ix]<=.5).sum(0)],1))
    return np.stack(a)

def profile(F,U,P,r,d,order,kept):
    rank=np.empty(len(order));rank[order]=np.arange(1,len(order)+1)
    x=np.c_[rank,F[:,1],F[:,2:5].mean(1),F[:,8:11].mean(1),F[:,11],
            F[:,12:15].mean(1),F[:,15],norm(U).mean(1),
            cKDTree(U[:,2]).query(U[:,2],6)[0][:,-1]]
    mask=np.zeros(len(F),bool);mask[kept]=True
    good=d<=.5
    result=[]
    for g in good.T:
        def avg(m):return x[m].mean(0) if m.any() else np.full(x.shape[1],np.nan)
        result.append(np.stack([avg(mask),avg(g&~mask),avg(g&mask),avg(mask&~g)]))
    return np.stack(result)
