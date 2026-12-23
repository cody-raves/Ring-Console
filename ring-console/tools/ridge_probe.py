"""Move forecasts across, not along, narrow bands of historical destinations."""
import numpy as np
from replay.recent_heading import norm,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def shift(dest,points,width):
    offset = dest[None]-points[:,None]
    w = np.exp(-.5*(norm(offset)/width)**2)
    mass = w.sum(1,keepdims=True)
    w /= np.maximum(mass,1e-12)
    mean = (w[...,None]*offset).sum(1)
    centered = offset-mean[:,None]
    cov = (w[...,None]*centered).transpose(0,2,1)@centered
    values,axes = np.linalg.eigh(cov)
    contrast = (values[:,1]-values[:,0])/(values.sum(1)+.05*width**2)
    normal = axes[:,:,0]
    cross = normal*(normal*mean).sum(1,keepdims=True)
    return contrast[:,None]*cross*mass/(mass+1)


def options(bank,x,z,t):
    yield z
    p = x[:,1,:2]
    room = x[:,1,2:]-z[:,2:]
    for width in (12.,25.,50.):
        delta = shift(bank[:,t-1,:2],z[:,:2],width)
        for gain in (.5,1.,2.):
            v = z[:,:2]+gain*delta-p
            yield np.c_[p+v/np.maximum(1.,norm(v)[:,None]/room),z[:,2]]


def replay(k,t,s):
    rows = []
    for bank,x,y,ref,_ in ladder.phase.batches(k,t,s):
        z = next(c for i,c in enumerate(ladder.phase.options(bank,x,ref,t))
                 if i==ladder.INDEX[k,t])
        calls = list(options(bank,x,z,t))
        for c in calls:
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-5)
        rows.append(np.column_stack([score(c,y) for c in calls]))
    return np.vstack(rows)


def evaluate(k,t):
    dev = np.vstack([replay(k,t,s) for s in ladder.phase.TRAIN])
    choice = int(dev.mean(0).argmax())
    print(k,t,choice,dev.mean(0)[[0,choice]].round(5),flush=True)
    first,second,hand = [replay(k,t,s) for s in ladder.TEST]
    archive = np.vstack([replay(k,t,"S30S1"),dev,first,second])
    for name,a in (("archive",archive),("S31",np.vstack([first,second])),
                   ("first",first),("latest",second),("hand",hand)):
        print(name,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),ladder.phase.guard(a,choice),flush=True)


if __name__=="__main__":
    for t in (3,4,5):
        for k in ("WE","SP"):
            evaluate(k,t)
