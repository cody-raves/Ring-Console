"""Fresh-selected terrain matching on R3. Private replay only."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import cv2
from replay import hybrid, transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


@lru_cache(None)
def surface(k):
    valid, mountains, _, _ = hybrid.layers(k)
    return cv2.blur((valid & ~mountains).astype(np.float32),(41,41))


def profile(k,parent):
    # Fixed compass directions; independent of actual child radius and center.
    angle = np.arange(24)*np.pi/12
    rays = np.c_[np.cos(angle),np.sin(angle)]
    delta = np.vstack([r*rays for r in (.25,.5,.75,1.)])
    coords = parent[:,None,:2]+parent[:,None,2:]*delta
    x,y = np.rint(coords).astype(int).transpose(2,0,1)
    return cv2.remap(surface(k),x.astype('f'),y.astype('f'),cv2.INTER_NEAREST)


def calls(k,b,x,z):
    yield z
    p = x[:,1,:2]
    q = b[:,1,:2]
    u = unit(b[:,2,:2]-q)
    local = np.exp(-.5*(norm(p[:,None]-q)/60)**2)
    difference = profile(k,x[:,1])[:,None]-profile(k,b[:,1])
    def vote(w):
        return w@u/(.2+w.sum(1,keepdims=True))
    v = z[:,:2]-p
    def turn(offset):
        return np.c_[p+norm(v)[:,None]*unit(unit(v)+.5*offset),z[:,2]]
    yield turn(vote(local))
    for diff in (difference[:,:,:48],difference):
        w = local*np.exp(-.5*np.mean(diff**2,axis=2)/.25**2)
        yield turn(vote(w))
        yield turn(vote(w)-vote(local))
        yield turn(vote(local)-vote(w))


def fresh(k):
    records = [json.loads(f.read_text(encoding="utf-8-sig"))
               for f in sorted(Path("replay/manual_calls").glob("*-r3.json"))]
    rows = [r for r in records if r["status"]=="scored" and r["map"]==k]
    x,y,z = [np.asarray([r[key] for r in rows]) for key in ("inputs","actual","outward_crop")]
    b = np.vstack(transfer_field.banks(k,"gameplay"))
    result = np.column_stack([score(c,y) for c in calls(k,b,x,z)])
    print(k,"fresh",(100*result).round(3),flush=True)
    return int(result[:,2:].mean(0).argmax()+2)


def evaluate(k,s,i):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        preds = list(calls(k,b,x,z))
        for c in preds:
            np.testing.assert_allclose(norm(c[:,:2]-x[:,1,:2]),norm(z[:,:2]-x[:,1,:2]),atol=1e-6)
        selected = preds[i]
        variants = [z,preds[1],selected]+[z+w*(selected-z) for w in (.25,.5,.75)]
        rows.append(np.column_stack([score(c,y) for c in variants]))
    return np.vstack(rows)


if __name__=="__main__":
    for k in ("WE","SP"):
        i = fresh(k)
        print("choice",i)
        groups = [evaluate(k,s,i) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        for a in (np.vstack(groups[:-1]),np.vstack(groups[4:6]),*groups[4:]):
            delta = a[:,2]-a[:,0]
            samples = np.random.default_rng(221).choice(delta,(5000,len(a)))
            print([ladder.summary(c) for c in a.T],ladder.phase.guard(a,2),
                  np.percentile(100*samples.mean(1),[2.5,97.5]).round(3),flush=True)
            print("lost hits", (100*a[(a[:,0]>=.8)&(a[:,2]<.8),:3:2]).round(2))
