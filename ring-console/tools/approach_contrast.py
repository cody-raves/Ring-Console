"""Incoming-pull tie breaks: train on local contrasts, evaluate one step ahead."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def dot(a,b):
    return (a*b).sum(-1)


def context(x):
    u = x[:,1,:2]-x[:,0,:2]
    frac = norm(u)/(x[:,0,2]-x[:,1,2])
    v = unit(x[:,0,:2]-677.5)
    return unit(u),frac,unit(v)


def local(x,q,a,ctx,exclude=False,swap=False):
    p = x[:,1,:2]
    dist = norm(p[:,None]-q)
    if exclude:
        np.fill_diagonal(dist,np.inf)
    i = dist.argmin(1)
    opp = np.where(a[i]@a.T<0,dist,np.inf)
    j = opp.argmin(1)
    idx = np.arange(len(p))
    gap = opp[idx,j]-dist[idx,i]
    active = (gap<40)&(dist[idx,i]<80)
    u,f,r = context(x)
    h,g,s = ctx

    def feats(k,l):
        axis = a[k]
        return np.c_[dot(u,h[l]),-abs(f-g[l]),dot(r,s[l]),
                     dot(u,axis),cross(u,axis)*cross(h[l],axis),
                     dot(u,axis)*dot(h[l],axis),
                     cross(u,r)*cross(h[l],s[l]),
                     dot(u,r)*dot(h[l],s[l]),
                     dot(u,axis)*(1-f),dot(u,axis)*(1-g[l])]
    delta = feats(j,i if swap else j)-feats(i,j if swap else i)
    return active,i,j,delta,np.where(active,gap,0)


def fit(bank,t):
    x = bank[:,t-3:t-1]
    q = x[:,1,:2]
    a = unit(bank[:,t-1,:2]-q)
    ctx = context(x)
    ok,i,j,d,gap = local(x,q,a,ctx,True)
    target = dot(a,a[j]-a[i])/2
    design = np.c_[gap/40,d][ok]
    beta = np.linalg.solve(design.T@design+8*np.eye(design.shape[1]),design.T@target[ok])
    return q,a,ctx,beta


def forecast(bank,x,z,t):
    q,a,ctx,beta = fit(bank,t)
    ok,i,j,d,gap = local(x,q,a,ctx)
    p = x[:,1,:2]
    v = z[:,:2]-p
    out = [z]
    def add(direction,gate):
        call = z.copy()
        call[gate,:2] = (p+unit(direction)*norm(v)[:,None])[gate]
        out.append(call)
    add(a[i],ok)
    add(np.where((d[:,0]>0)[:,None],a[j],a[i]),ok)
    # Same distance prior, real contrast versus swapped approach descriptors.
    for sign in (1,-1):
        if sign==-1:
            d = local(x,q,a,ctx,swap=True)[3]
        margin = d@beta[1:]
        add(np.where((margin+gap/40*beta[0]>0)[:,None],a[j],a[i]),ok)
        add(unit(v)+np.clip(margin,-.5,.5)[:,None]*(a[j]-a[i])*.5,ok)
    return ok,np.stack(out,1)


def evaluate(k,t,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = list(ladder.phase.options(bank,x,z,t))[ladder.INDEX[k,t]]
        ok,calls = forecast(bank,x,ref,t)
        assert np.all(norm(calls[:,:,:2]-x[:,1,None,:2])+calls[:,:,2]<=x[:,1,2:]+1e-5)
        rows.append(np.column_stack([ok]+[score(c,y) for c in calls.transpose(1,0,2)]))
    return np.vstack(rows)


def run(k,t):
    groups = {s:evaluate(k,t,s) for s in (*ladder.TEST,"S30S1",*ladder.phase.TRAIN)}
    test = np.vstack([groups[s] for s in ladder.TEST[:2]])
    mixed = np.vstack([test]+[groups[s] for s in ("S30S1",*ladder.phase.TRAIN)])
    print(k,t)
    for name,b in (("mixed",mixed),("S31",test),("latest",groups["S31S2"]),("hand",groups["gameplay"])):
        a = b[b[:,0]>0,1:]
        print(name,len(a),(a.mean(0)*100).round(2) if len(a) else "-",
              *[ladder.summary(b[:,j]) for j in (1,5)],flush=True)


def midpoint(bank,x,z):
    """Exploratory SP5 only. Keep reference if nearest distance is tied."""
    q = bank[:,3,:2]
    a = unit(bank[:,4,:2]-q)
    ok,i,j,_,gap = local(x,q,a,context(bank[:,2:4]))
    p = x[:,1,:2]
    distances = norm(p[:,None]-q)
    unique = (distances==distances.min(1,keepdims=True)).sum(1)==1
    v = z[:,:2]-p
    bisector = unit(v)+a[i]
    out = [z]
    for limit in (30,60,90):
        active = (ok & unique & (dot(unit(v),a[i])<np.cos(np.deg2rad(limit)))
                  & (norm(bisector)>1e-6) & (norm(a[i])>.9))
        call = z.copy()
        call[active,:2] = (p+unit(bisector)*norm(v)[:,None])[active]
        out.append(call)
    return np.stack(out,1)


def shadow_sp5(pairs):
    """Return reference and 90-degree trial; observed R3/R4 only."""
    from replay import combined_field,transfer_field
    x = np.asarray(pairs,float)
    if (x.ndim!=3 or x.shape[1:]!=(2,3) or not len(x) or not np.isfinite(x).all()
            or np.any(x[:,0,2]<=x[:,1,2]) or np.any(x[:,1,2]<=0)):
        raise ValueError("Expected measured R3 and R4 on 1355 panel")
    b = np.vstack(transfer_field.banks("SP","gameplay"))
    z = combined_field.predict("SP",5,x,"gameplay")
    return midpoint(b,x,z)[:,[0,3]]


def check_midpoint():
    from replay import combined_field,transfer_field
    rng = np.random.default_rng(1181)
    groups = {}
    for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST):
        rows = []
        for bank,x,y,z,_ in ladder.phase.batches("SP",5,s):
            calls = midpoint(bank,x,z)
            rows.append(np.column_stack([score(c,y) for c in calls.transpose(1,0,2)]))
        groups[s] = np.vstack(rows)
    test = np.vstack([groups[s] for s in ladder.TEST[:2]])
    for name,b in (("mixed",np.vstack(list(groups.values())[:-1])),("S31",test),
                   ("latest",groups["S31S2"]),("hand",groups["gameplay"])):
        print(name,*[ladder.summary(v) for v in b.T])
    bootstrap = rng.integers(len(test),size=(5000,len(test)))
    for j in (1,2,3):
        ci = np.percentile((test[:,j]-test[:,0])[bootstrap].mean(1)*100,[2.5,97.5])
        print(30*j,"degree interval",ci)
    runs = []
    for s in ladder.TEST[:2]:
        bank = np.vstack(transfer_field.banks("SP",s))
        _,x,y,_,_ = next(ladder.phase.batches("SP",5,s))
        pairs = np.tile(x,(32,1,1))
        pairs += rng.normal(size=pairs.shape)*[2,2,1]
        z = combined_field.predict("SP",5,pairs,s)
        calls = midpoint(bank,pairs,z)
        runs.append(np.stack([score(calls[:,j],np.tile(y,(32,1))).reshape(32,-1)
                              for j in range(4)],axis=0))
    old,*variants = np.concatenate(runs,axis=2)
    for new in variants:
        print("mean wins, hits/severe nonloss",sum((new-old).mean(1)>0),
              sum((new>=.8).sum(1)>=(old>=.8).sum(1)),sum((new<.3).sum(1)<=(old<.3).sum(1)))


if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
    check_midpoint()
