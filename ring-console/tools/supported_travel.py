"""R3 only: estimate distance from same-heading examples when regional support is high."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def adjust(bank,x,z):
    p = x[:,1,:2]
    v = z[:,:2]-p
    room = x[:,1,2:]-z[:,2:]
    q = bank[:,1,:2]
    d = norm(p[:,None]-q)
    move = (bank[:,2,:2]-q)/(bank[:,1,2:]-bank[:,2,2:])
    align = unit(v)@unit(move).T
    broad = np.exp(-.5*(d/75)**2)
    support = (broad*align).sum(1)/np.maximum(broad.sum(1),1e-9)
    weights = np.exp(-.5*(d/35)**2+5*(align-1))
    mass = weights.sum(1,keepdims=True)
    target = np.minimum(room,room*(weights*norm(move)).sum(1,keepdims=True)/(mass+1e-9))
    step = norm(v)[:,None]
    travel = step+.5*(target-step)*np.minimum(1,mass)
    out = z.copy()
    active = (support>=.5)&(step[:,0]>1e-8)
    out[active,:2] = (p+travel*unit(v))[active]
    assert np.all(norm(out[:,:2]-p)<=room[:,0]+1e-5)
    return out


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        new = adjust(b,x,z)
        rows.append(np.column_stack([score(z,y),score(new,y)]))
    return np.vstack(rows)


if __name__=="__main__":
    for k in ladder.phase.MAPS:
        dev = np.vstack([evaluate(k,s) for s in ladder.phase.TRAIN])
        first,second,hand = [evaluate(k,s) for s in ladder.TEST]
        test = np.vstack([first,second])
        mixed = np.vstack([evaluate(k,"S30S1"),dev,test])
        rng = np.random.default_rng(128)
        for name,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
            delta = a[:,1]-a[:,0]
            ci = np.percentile(rng.choice(delta,(5000,len(a))).mean(1)*100,[2.5,97.5])
            print(k,name,*[ladder.summary(v) for v in a.T],sum(delta>1e-6),sum(delta< -1e-6),ci)
