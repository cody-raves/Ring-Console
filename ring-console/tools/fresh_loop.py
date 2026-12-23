"""Fit a small R3 center correction on scored manual games, then replay frozen."""
from pathlib import Path
import json
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def frame(x):
    v = unit(x[:,1,:2]-x[:,0,:2])
    return np.stack([v,np.column_stack([-v[:,1],v[:,0]])],axis=1)


def fit(x,z,y):
    # Express errors in the incoming frame, shrink toward zero (four prior games).
    room = x[:,1,2:]-z[:,2:]
    r = (y[:,:2]-z[:,:2])/room
    return np.einsum("nij,nj->i",frame(x),r)/(4+len(x))


def adjust(x,z,coef):
    p = x[:,1,:2]
    room = x[:,1,2:]-z[:,2:]
    v = (z[:,:2]-p)/room + coef@frame(x)
    return np.c_[p+room*v/np.maximum(1.,norm(v)[:,None]),z[:,2]]


def fresh(k):
    rows = [json.loads(f.read_text(encoding="utf-8-sig"))
            for f in sorted(Path("replay/manual_calls").glob("*-r3.json"))]
    rows = [r for r in rows if r["map"]==k and r["status"]=="scored"]
    assert rows and len(set(r["name"] for r in rows))==len(rows)
    x,z,y = [np.asarray([r[field] for r in rows]) for field in ("inputs","outward_crop","actual")]
    coef = fit(x,z,y)
    print(k,"frozen",coef,"blind",[round(r["announced_iou"]*100,2) for r in rows],
          "replay",(100*score(z,y)).round(2),"fit",(100*score(adjust(x,z,coef),y)).round(2))
    return coef,x[:,1,:2]


def evaluate(k,s,frozen):
    coef,centers = frozen
    rows=[]
    for _,x,y,z,_ in ladder.phase.batches(k,3,s):
        c = adjust(x,z,coef)
        assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2] <= x[:,1,2]+1e-6)
        # Same 55px neighborhood as prefix_vote; keep distant calls unchanged.
        dist = norm(x[:,None,1,:2]-centers).min(1)
        weight = np.maximum(0.,1.-(dist/55.)**2)**2
        local = z+weight[:,None]*(c-z)
        rows.append(np.column_stack([score(z,y),score(c,y),score(local,y)]))
    return np.vstack(rows)


if __name__=="__main__":
    for k in ("WE","SP"):
        coef = fresh(k)
        groups=[evaluate(k,s,coef) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        for name,a in [("archive",np.vstack(groups[:-1])),("S31",np.vstack(groups[4:6])),
                       ("prior hand",groups[-1])]:
            delta = a[:,2]-a[:,0]
            samples = np.random.default_rng(837).choice(delta,(5000,len(a)))
            print(name,[ladder.summary(c) for c in a.T],"local changed",sum(abs(delta)>1e-8),
                  np.percentile(samples.mean(1)*100,[2.5,97.5]).round(3))
