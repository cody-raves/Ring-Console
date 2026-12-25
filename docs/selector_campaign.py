"""Frozen 50-path reranking. Fit on development only; all features rank-scaled."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from selector_audit import ranks,norm

families=['explain','pair','cluster','reverse','regional','hybrid']
runners=['balanced','sparse','broad','anchor','local','restart']
def features(ev,h,p,D):
    # Bin endings in R2-centered cells of one R5 diameter.
    cell=np.floor((p[:,:,2,:2]-h[:,None,1,:2])/(2*p[:,:,2,2,None])+.5)
    same=(cell[:,:,None]==cell[:,None]).all(3)
    size=same.sum(2)
    avg=lambda x:(same@x[...,None])[...,0]/size
    ev={**ev,'size':ranks(size),'consensus':ranks(avg(ev['raw'])),
        'coherence':ranks(avg(ev['support'])),'medoid':ranks(-(same*D).sum(2)/size)}
    for j,axis in enumerate('xy'):
        reg=(h[:,None,1,j]-677.5)/677.5
        for f in ['local','raw','sector','history']:
            ev[axis+f]=ev[f]*reg
    names=['raw agreement support fit turn spl',
           'raw agreement sector support fit local spl free turn history edge density',
           'raw size consensus coherence medoid local agreement spl',
           'raw fit inward travel edge sideways continuation sector free',
           'raw local history support sector xlocal ylocal xraw yraw xsector ysector xhistory yhistory',
           'raw agreement fit support density local sector edge turn spl flat history consensus free']
    return [(line,np.ascontiguousarray(np.stack([ev[n] for n in line.split()],2))) for line in names],same

def scores(x,w,same,fam):
    n,m,b=x.shape
    score=(x.reshape(-1,b)@w.T).reshape(n,m,-1)
    if fam==2:
        # Winning cell by mean utility, then best member.
        means=(same@score)/same.sum(2)[:,:,None]
        score=means+1e-8*score
    return score

def run(job):
    fam,runner,seed,x,same,hit,io=job
    rng=np.random.default_rng(seed)
    n,m,b=x.shape
    best=None
    trace=[]
    if fam==1:
        pos=np.where(hit.any(1),hit.sum(1),1)
        neg=(m-hit.sum(1)).clip(1)
        contrast=((hit/pos[:,None]-(~hit)/neg[:,None])*hit.any(1)[:,None])
        pair=(x*contrast[:,:,None]).sum(1)[hit.any(1)]
    for g in range(50):
        w=rng.normal(size=(12,b))
        w[:,0]+=1
        if g:
            ids=rng.integers(0,3,(2,10))
            w[:10]=elite[ids].mean(0)+rng.normal(size=(10,b))*(.35-.006*g)
        if runner==1:w[:,1:]*=rng.random((12,b-1))>.4
        if runner==2:w[:,1:]*=1.25
        if runner==3:w[:,0]=abs(w[:,0])+1
        if runner==4:w[:,1:]*=.65
        if runner==5 and g%10==0:w=rng.normal(size=w.shape)
        w=w/norm(w)[:,None].clip(1e-10)
        idx=scores(x,w,same,fam).argmax(1)
        val=hit[np.arange(n)[:,None],idx].sum(0)+.5*io[np.arange(n)[:,None],idx].mean(0)
        if fam==1:
            val=(pair@w.T>0).sum(0)+val/(n+1)
        if best is not None:
            val=np.r_[val,best]
            w=np.vstack([w,elite])
        ix=np.argsort(-val,kind='stable')[:3]
        best=val[ix];elite=w[ix]
        trace.append(float(best[0]))
    return elite[0],trace

def campaign(train,test,hit,io,k):
    jobs=[]
    for fam,(_,x) in enumerate(train[0]):
        for runner in range(6):
            for seed in range(5):
                jobs.append((fam,runner,100000*k+1000*fam+10*runner+seed,x,train[1],hit,io))
    with ThreadPoolExecutor(6) as ex:results=list(ex.map(run,jobs))
    logs=[];orders={}
    for fam,(names,x) in enumerate(test[0]):
        block=results[fam*30:fam*30+30]
        w=np.stack([a for a,_ in block])
        sc=scores(x,w,test[1],fam)
        rr=ranks(sc)
        for i,(weight,trace) in enumerate(block):
            logs.append((families[fam],runners[i//5],jobs[30*fam+i][2],names,weight.tolist(),trace))
            orders[f'{families[fam]}_{i//5}_{i%5}']=np.argsort(-sc[:,:,i],axis=1,kind='stable')
        orders[families[fam]]=np.argsort(-rr.mean(2),axis=1,kind='stable')
        for seed in range(5):
            orders[f'{families[fam]}_seed{seed}']=np.argsort(-rr[:,:,seed::5].mean(2),axis=1,kind='stable')
    return orders,logs
