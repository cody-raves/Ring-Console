"""Apply the terrain contrast to short predicted WE R3 moves only."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from . import terrain_match as tm
else:
    import terrain_match as tm


def apply(bank,x,z,cut=.65,tight=False):
    p = x[:,1,:2]
    mask = norm(z[:,:2]-p) <= cut*(x[:,1,2]-z[:,2])
    if tight:
        mask &= norm(p-x[:,0,:2]) >= .95*(x[:,0,2]-x[:,1,2])
    result = z.copy()
    if mask.any():
        result[mask] = next(c for i,c in enumerate(tm.calls("WE",bank,x[mask],z[mask])) if i==4)
    np.testing.assert_array_equal(result[~mask],z[~mask])
    np.testing.assert_allclose(norm(result[:,:2]-p),norm(z[:,:2]-p),atol=1e-6)
    return result


def evaluate(split, key="WE"):
    rows = []
    for b,x,y,z,_ in tm.ladder.phase.batches(key,3,split):
        c = apply(b,x,z) if key=="WE" else z
        d = apply(b,x,z,tight=True) if key=="WE" else z
        p = x[:,1,:2]
        tight = norm(p-x[:,0,:2]) >= .95*(x[:,0,2]-x[:,1,2])
        short = norm(z[:,:2]-p) <= .65*(x[:,1,2]-z[:,2])
        # Hindsight: contribution to total mean if only the heading were known.
        v = y[:,:2]-p
        ideal = np.c_[p+v*(norm(z[:,:2]-p)/np.maximum(norm(v),1e-8))[:,None],z[:,2]]
        rows.append(np.c_[score(z,y),score(c,y),score(d,y),norm(d[:,:2]-z[:,:2]),
                          tight,short,score(ideal,y)])
    return np.vstack(rows)


def breakdown(key,groups):
    for label,a in (("mixed",np.vstack(groups[:-1])),("S31",np.vstack(groups[4:6]))):
        for tight in (0,1):
            for short in (0,1):
                b = a[(a[:,4]==tight)&(a[:,5]==short)]
                if len(b):
                    print(key,label,"tight",tight,"short",short,tm.ladder.summary(b[:,0]),
                          "heading opportunity pp",round(100*(b[:,6]-b[:,0]).sum()/len(a),2))


if __name__=="__main__":
    tm.fresh("WE")
    splits = ("S30S1",*tm.ladder.phase.TRAIN,*tm.ladder.TEST)
    groups = [evaluate(s) for s in splits]
    breakdown("WE",groups)
    breakdown("SP",[evaluate(s,"SP") for s in splits])
    for name,a in zip(("mixed","S31",*splits),[np.vstack(groups[:-1]),np.vstack(groups[4:6]),*groups]):
        delta = a[:,2]-a[:,0]
        samples = np.random.default_rng(221).choice(delta,(5000,len(a)))
        print(name,[tm.ladder.summary(c) for c in a[:,:3].T],sum(a[:,3]>1e-6),
              tm.ladder.phase.guard(a,2),np.percentile(100*samples.mean(1),[2.5,97.5]).round(3))
