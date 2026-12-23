"""R3 travel calibration after near-tangent R2 pulls. Private replay."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def features(x,z):
    p = x[:,1,:2]
    incoming = norm(p-x[:,0,:2])/(x[:,0,2]-x[:,1,2])
    room = x[:,1,2]-z[:,2]
    length = norm(z[:,:2]-p)/room
    return incoming,length,room


def diagnostic(x,y,z):
    incoming,length,room = features(x,z)
    p = x[:,1,:2]
    truth = (y[:,:2]-p)/room[:,None]
    projected = (truth*unit(z[:,:2]-p)).sum(1)
    return np.c_[incoming,length,norm(truth),projected,score(z,y)]


def correction(x,z,gain):
    incoming,length,room = features(x,z)
    p = x[:,1,:2]
    active = (incoming >= .95) & (length <= .65)
    change = np.where(active,gain,0.)
    new = room*np.clip(length+change,0.,1.)
    return np.c_[p+unit(z[:,:2]-p)*new[:,None],z[:,2]]


def check(k,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        variants = [correction(x,z,g) for g in (.1,.25,-.1)]
        for c in variants:
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-6)
        rows.append(np.column_stack([diagnostic(x,y,z),*[score(c,y) for c in variants]]))
    return np.vstack(rows)


def report(name,a):
    tight = a[:,0]>=.95
    short = a[:,1]<=.65
    for label,mask in (("tight",tight),("loose",~tight),("target",tight&short)):
        b = a[mask]
        if len(b):
            print(name,label,len(b),np.round(100*b[:,1:4].mean(0),2),
                  "pct overlap",np.round(100*b[:,4:].mean(0),2))
    print("total", [ladder.summary(c) for c in a[:,4:].T])


if __name__=="__main__":
    for k in ("WE","SP"):
        groups = [check(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        report(k+" mixed",np.vstack(groups[:-1]))
        report(k+" S31",np.vstack(groups[4:6]))
        report(k+" hand",groups[-1])
