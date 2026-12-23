"""Predict large one-step angle errors using only past paths and observed pairs."""
import numpy as np
from replay.recent_heading import norm, unit, score
from replay.grid_learning_curve import estimate
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def dot(a,b):
    return (a*b).sum(-1)


def features(bank,x,z,t):
    p = x[:,1,:2]
    v = z[:,:2]-p
    u = unit(v)
    side = np.c_[-u[:,1],u[:,0]]
    q = bank[:,t-2,:2]
    d = norm(p[:,None]-q)
    a = unit(bank[:,t-1,:2]-q)
    follow,cross = u@a.T,side@a.T
    near = d.min(1)
    opposite = np.where(follow<0,d,500).min(1)
    aligned = np.where(follow>.866,d,500).min(1)
    approach = p-x[:,0,:2]
    room = x[:,1,2]-z[:,2]
    f = [near/55,np.minimum(opposite,160)/80,np.minimum(aligned,160)/80,
         norm(v)/room,norm(p-677.5)/400,
         norm(approach)/(x[:,0,2]-x[:,1,2])]
    odd = []
    for axis in (approach,p-677.5,x[:,0,:2]-677.5):
        f.append(dot(unit(axis),u))
        odd.append(dot(unit(axis),side))
    for width in (32,75):
        cost = (d/width)**2
        w = np.exp(-.5*(cost-cost.min(1,keepdims=True)))
        w /= w.sum(1,keepdims=True)
        offset = (q-p[:,None])/width
        f.extend([dot(w,follow),dot(w,follow**2),norm(w),norm(w@a)])
        odd.extend([dot(w,cross),dot(w,cross*follow),
                    dot(w,cross*dot(offset,u[:,None])),
                    dot(w,follow*dot(offset,side[:,None]))])
    return np.column_stack(f),np.column_stack(odd)


def fit(k,t,bank):
    # Out-of-fold proxy calls; no training outcome in its own features.
    folds = np.random.default_rng(907).permutation(len(bank))%5
    rows = []
    for fold in range(5):
        prior = bank[folds!=fold]
        path = bank[folds==fold]
        x = path[:,t-3:t-1]
        z = estimate(k,t,prior,x)
        f,g = features(prior,x,z,t)
        u = unit(z[:,:2]-x[:,1,:2])
        actual = unit(path[:,t-1,:2]-x[:,1,:2])
        rows.append((f,g,dot(u,actual),dot(np.c_[-u[:,1],u[:,0]],actual)))
    f,g,c,s = [np.concatenate(a) for a in zip(*rows)]
    bad = (c<np.cos(np.pi/6)).astype(float)
    mean = f.mean(0)
    def ridge(a,y):
        return np.linalg.solve(a.T@a+4*np.eye(a.shape[1]),a.T@y)
    return mean,bad.mean(),ridge(f-mean,bad-bad.mean()),ridge(g,s*bad)


def predict(k,t,bank,x,z):
    mean,base,beta,gamma = fit(k,t,bank)
    f,g = features(bank,x,z,t)
    risk = base+(f-mean)@beta
    slip = np.clip(g@gamma,-.5,.5)
    p = x[:,1,:2]
    v = z[:,:2]-p
    side = np.c_[-v[:,1],v[:,0]]
    calls = [z]
    for limit in (base,base+.15):
        gate = np.clip((risk-limit)*5,0,1)[:,None]
        for turn,shrink in ((1,0),(0,.2),(1,.2)):
            angle = turn*slip[:,None]*gate
            step = (v*np.cos(angle)+side*np.sin(angle))*(1-shrink*gate)
            calls.append(np.c_[p+step,z[:,2]])
    return risk,np.stack(calls,1)


def evaluate(k,t,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = list(ladder.phase.options(bank,x,z,t))[ladder.INDEX[k,t]]
        risk,calls = predict(k,t,bank,x,ref)
        p = x[:,1,:2]
        assert np.all(norm(calls[:,:,:2]-p[:,None])+calls[:,:,2]<=x[:,1,2:]+1e-5)
        bad = dot(unit(ref[:,:2]-p),unit(y[:,:2]-p))<np.cos(np.pi/6)
        rows.append(np.column_stack([risk,bad]+[score(c,y) for c in calls.transpose(1,0,2)]))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    choice = 3+int(dev[:,3:].mean(0).argmax())
    threshold = np.quantile(dev[:,0],.75)
    print(k,t,choice-2,threshold,flush=True)
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for label,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        flag = a[:,0]>=threshold
        bad = a[:,1]>0
        print(label,ladder.summary(a[:,2]),ladder.summary(a[:,choice]),
              "alerts/caught/all",sum(flag),sum(flag&bad),sum(bad),
              "flagged mean",a[flag][:,[2,choice]].mean(0).round(4) if flag.any() else None,flush=True)


if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
