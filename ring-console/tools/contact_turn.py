"""Conditional travel by incoming clearance and predicted turn. Private replay."""
import numpy as np
from replay.recent_heading import unit,norm
if __package__:
    from . import profile_ladder as ladder,fresh_local,frame_shift
else:
    import profile_ladder as ladder,fresh_local,frame_shift


def features(x,v):
    incoming = x[:,1,:2]-x[:,0,:2]
    gap = x[:,0,2]-x[:,1,2]-norm(incoming)
    cosine = (unit(incoming)*unit(v)).sum(1)
    return gap,np.arccos(np.clip(cosine,-1,1))


def radial_turn(x):
    radial = x[:,0,:2]-677.5
    incoming = x[:,1,:2]-x[:,0,:2]
    return np.arccos(np.clip((unit(radial)*unit(incoming)).sum(1),-1,1))


def predict(b,x,z,t):
    past = b[:,t-3:t]
    step = past[:,2,:2]-past[:,1,:2]
    room = past[:,1,2]-past[:,2,2]
    travel = np.minimum(norm(step)/room,1)
    g,a = features(past[:,:2],step)
    p = x[:,1,:2]
    v = z[:,:2]-p
    gap,angle = features(x,v)
    reach = x[:,1,2]-z[:,2]
    fraction = norm(v)/reach
    same = (gap[:,None]<=2)==(g<=2)
    out = [z]
    radial = radial_turn(x)[:,None]-radial_turn(past)
    for scale,origin in ((None,False),(20,False),(45,False),(20,True),(45,True)):
        w = same.astype(float)
        if scale:
            w *= np.exp(-.5*((angle[:,None]-a)/np.deg2rad(scale))**2)
        if origin:
            w *= np.exp(-.5*(radial/np.deg2rad(30))**2)
        median = np.argsort(travel)
        cumulative = np.cumsum(w[:,median],axis=1)
        est = travel[median[(cumulative>=.5*cumulative[:, -1:]).argmax(1)]]
        weight = np.minimum(w.sum(1)/12,1)
        for blend in (.25,.65):
            new = fraction+blend*weight*(est-fraction)
            out.append(np.c_[p+unit(v)*(new*reach)[:,None],z[:,2]])
    gate = (gap<=2)&(fraction>(.65 if t==3 else .45))
    for i in (3 if t==3 else 5,7 if t==3 else 9):
        out.append(np.where(gate[:,None],out[i],z))
    calls = np.stack(out,1)
    assert np.all(norm(calls[:,:,:2]-p[:,None])+calls[:,:,2]<=x[:,1,2:]+1e-5)
    return calls


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,t,s):
        if s=="gameplay":
            a,_ = fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            ref = frame_shift.forecast(k,t,x,s)
        else:
            ref = list(ladder.phase.options(b,x,z,t))[ladder.INDEX[k,t]]
        rows.append(fresh_local.scores(predict(b,x,ref,t),y))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    j = 3+np.argmax(dev[:,3:7].mean(0))
    print(k,t,j,"dev",np.round(dev.mean(0)*100,3),flush=True)
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for label,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(label,*[ladder.summary(a[:,i]) for i in (0,j,j+4,11,12)],flush=True)


def stress(k,t):
    rng = np.random.default_rng(431)
    batches = []
    for s in ladder.TEST[:2]:
        b,x,y,_,_ = next(ladder.phase.batches(k,t,s))
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        ref = frame_shift.forecast(k,t,pairs,s)
        a = fresh_local.scores(predict(b,pairs,ref,t)[:,[0,11,12]],np.tile(y,(9,1)))
        batches.append(a.reshape(9,len(x),3))
    a = np.concatenate(batches,axis=1)
    d = (a[:,:,1:]-a[:,:,:1])*100
    samples = rng.choice(d[0],size=(5000,a.shape[1]),axis=0).mean(1)
    print(k,t,"CI",np.percentile(samples,[2.5,97.5],axis=0),
          "noise wins",(d[1:].mean(1)>0).sum(0),"noise gain",d[1:].mean((0,1)))


if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
        stress(*key)
