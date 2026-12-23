"""Measure unexpected incoming movement against unexpected outgoing movement."""
import numpy as np
from scipy.linalg import solve
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def gram(a,b,width):
    return np.exp(-.5*(norm(a[:,None]-b)/width)**2)


def innovations(bank,x,t,width):
    # Ridge regression innovations; diagonal correction deletes self on each row.
    q = bank[:,t-2,:2]
    p = x[:,1,:2]
    def step(u,v):
        return (v[:,:2]-u[:,:2])/(u[:,2:]-v[:,2:])
    a,b,c = bank[:,t-3:t].transpose(1,0,2)
    data = np.c_[step(a,b),step(b,c)]
    eye = np.eye(len(q))
    inv = solve(gram(q,q,width)+.35*eye,eye,assume_a="pos")
    weights = inv@data
    past = weights/np.diag(inv)[:,None]
    expected = gram(p,q,width)@weights
    incoming = step(x[:,0],x[:,1])-expected[:,:2]
    return past,incoming,expected[:,2:]


def options(bank,x,z,t):
    yield z
    p = x[:,1,:2]
    room = x[:,1,2:]-z[:,2:]
    base = (z[:,:2]-p)/room
    for width in (40.,100.):
        past,inc,_ = innovations(bank,x,t,width)
        # Within-location slope, globally shared or localized. No query answer.
        a,b = past[:,:2],past[:,2:]
        local = gram(p,bank[:,t-2,:2],120.)
        for w in (np.ones_like(local),local):
            slope = (w@(a*b).sum(1))/(w@(a*a).sum(1)+2)
            direct = slope[:,None]*inc
            odd = (w[:,:,None]*a).transpose(0,2,1)
            coef = np.linalg.solve(odd@a+2*np.eye(2),odd@b)
            full = np.einsum("ij,ijk->ik",inc,coef)
            for correction in (direct,full):
                for gain in (.5,1.):
                    v = base+gain*correction
                    yield np.c_[p+room*v/np.maximum(1.,norm(v)[:,None]),z[:,2]]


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


def isolate(k,t):
    # Matched location-only predictor vs the same predictor plus prior movement.
    rows = []
    for s in ladder.TEST:
        for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
            p = x[:,1,:2]
            room = x[:,1,2:]-z[:,2:]
            def call(v):
                return np.c_[p+room*v/np.maximum(1.,norm(v)[:,None]),z[:,2]]
            scores = []
            for width in (40.,100.):
                past,inc,base = innovations(bank,x,t,width)
                a,b = past[:,:2],past[:,2:]
                slope = (a*b).sum()/((a*a).sum()+2)
                coef = np.linalg.solve(a.T@a+2*np.eye(2),a.T@b)
                for v in (base,base+inc*slope,base+inc@coef):
                    scores.append(score(call(v),y))
            rows.append(np.column_stack(scores))
    for label,a in (("S31",np.vstack(rows[:2])),("hand",rows[-1])):
        print(k,t,label,(a.mean(0)*100).round(3))


def evaluate(k,t):
    dev = np.vstack([replay(k,t,s) for s in ladder.phase.TRAIN])
    choice = int(dev.mean(0).argmax())
    print(k,t,choice,dev.mean(0)[[0,choice]].round(5),flush=True)
    first,second,hand = [replay(k,t,s) for s in ladder.TEST]
    archive = np.vstack([replay(k,t,"S30S1"),dev,first,second])
    for name,a in (("archive",archive),("S31",np.vstack([first,second])),
                   ("first",first),("latest",second),("hand",hand)):
        print(name,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),ladder.phase.guard(a,choice),flush=True)


def damp(k,index):
    groups = []
    for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST):
        rows = []
        for bank,x,y,ref,_ in ladder.phase.batches(k,5,s):
            z = list(ladder.phase.options(bank,x,ref,5))[ladder.INDEX[k,5]]
            c = list(options(bank,x,z,5))[index]
            calls = [z+g*(c-z) for g in (0,.25,.5,1)]
            rows.append(np.column_stack([score(f(v),y) for f in (np.asarray,np.rint) for v in calls]))
        groups.append(np.vstack(rows))
    for a in (np.vstack(groups[:-1]),np.vstack(groups[-3:-1]),*groups[-3:]):
        print(k,"R5 raw then pixel",[ladder.summary(c) for c in a.T])


if __name__=="__main__":
    for t in (3,4,5):
        for k in ("WE","SP"):
            evaluate(k,t)
            isolate(k,t)
    damp("WE",1)
    damp("SP",10)
