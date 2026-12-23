"""Incremental value of measured R1-R3 triples. No fabricated R4/R5."""
import json
from pathlib import Path
import numpy as np
from replay import season_priority as pr, grid_learning_curve as grid, transfer_field
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def update(k, bank, x, ref, extra):
    # Apply only the change in the compact model caused by adding triples.
    base = grid.estimate(k,3,bank[:,:3],x)
    revised = grid.estimate(k,3,np.vstack([bank[:,:3],extra]),x)
    def shift(z):
        return (z[:,:2]-x[:,1,:2])/(x[:,1,2:]-z[:,2:])
    v = shift(ref)+shift(revised)-shift(base)
    room = x[:,1,2:]-ref[:,2:]
    changed = np.c_[x[:,1,:2]+room*v/np.maximum(1,norm(v)[:,None]),ref[:,2]]
    near = norm(x[:,1,None,:2]-extra[:,1,:2]).min(1)<40
    return ref, changed, np.where(near[:,None],changed,ref), near


def evaluate(k, bank, x, y, z, extra):
    assert not np.any(np.all(x[:,None]==extra[None,:,:2],axis=(2,3)))
    a,b,c,near = update(k,bank,x,z,extra)
    return np.column_stack([score(v,y) for v in (a,b,c)]+[near])


def report(label,a):
    print(label, *[ladder.summary(col) for col in a[:,:3].T], "near",int(a[:,3].sum()),flush=True)


def hand(k):
    bank,x,y,z,_ = next(ladder.phase.batches(k,3,"gameplay"))
    triples = np.concatenate([x,y[:,None]],axis=1)
    assert len(triples)==sum(r["key"]==k and r["target"]==3 for r in pr.read(pr.HAND))
    rows = [evaluate(k,bank,x[i:i+1],y[i:i+1],z[i:i+1],np.delete(triples,i,axis=0))
            for i in range(len(x))]
    report(k+" hand LOO",np.vstack(rows))
    for f in sorted(Path("replay/manual_calls").glob("*-r3.json")):
        r = json.loads(f.read_text(encoding="utf-8-sig"))
        if r["map"]==k and r.get("actual"):
            q,t,g = [np.array([r[name]]) for name in ("inputs","actual","outward_crop")]
            report(k+" later replay",evaluate(k,bank,q,t,g,triples))


def replay(k):
    # Stand in for eight new measurements using disjoint earlier public games.
    # Score compact-only before/after to keep reserved labels out of the reference.
    rng = np.random.default_rng(472)
    results = []
    for s in ladder.TEST[:2]:
        public,extra = transfer_field.banks(k,s)
        _,x,y,_,_ = next(ladder.phase.batches(k,3,s))
        trials = []
        for _ in range(16):
            order = rng.permutation(len(public))
            base = np.vstack([extra,public[order[32:]]])
            pool = public[order[:32],:3]
            d = norm(pool[:,1,None,:2]-base[:,1,:2])
            third = np.partition(d,2,axis=1)[:,2]
            choices = [pool[:8],pool[np.argsort(-third)[:8]],pool[np.argsort(third)[:8]]]
            calls = [grid.estimate(k,3,b,x) for b in [base,*[np.vstack([base[:,:3],v]) for v in choices]]]
            trials.append(np.column_stack([score(z,y) for z in calls]))
        results.append(np.array(trials))
    for name,a in zip(("S31S1","S31S2","S31"),[*results,np.concatenate(results,axis=1)]):
        print(k,name,"base/random/sparse/dense", (100*a.mean((0,1))).round(3),
              "better trials", (a.mean(1)>a.mean(1)[:,0:1]).sum(0),
              "hits",(a>=.8).sum(1).mean(0),"severe",(a<.3).sum(1).mean(0),flush=True)


def season_check(k):
    from replay import forward_data
    public,extra = transfer_field.banks(k,"S31S1")
    base = np.vstack([public,extra])
    paths,_,_,tags = forward_data._snapshot(k)
    fresh = paths[[a=={"S31S1"} for a in tags],:3]
    _,x,y,_ = forward_data.cases(k,"S31S2",3)
    ref = grid.estimate(k,3,base,x)
    report(k+" split1 to split2", evaluate(k,base,x,y,ref,fresh))
    # Same-split crossfit, not chronological within each split.
    for s in ladder.TEST[:2]:
        bank = np.vstack(transfer_field.banks(k,s))
        _,x,y,z,_ = next(ladder.phase.batches(k,3,s))
        seq = np.concatenate([x,y[:,None]],axis=1)
        folds = []
        for fold in range(5):
            test = np.arange(len(x))%5==fold
            folds.append(evaluate(k,bank,x[test],y[test],z[test],seq[~test]))
        a = np.vstack(folds)
        report(k+" crossfit "+s,a)


def retrospective(k):
    # Future hand games are intentionally added to historical fits for
    # sensitivity only. These are NOT time-ordered accuracy estimates.
    _,x,y,_,_ = next(ladder.phase.batches(k,3,"gameplay"))
    triples = np.concatenate([x,y[:,None]],axis=1)
    rows = []
    for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2]):
        for bank,q,t,z,_ in ladder.phase.batches(k,3,s):
            rows.append(evaluate(k,bank,q,t,z,triples))
    a = np.vstack(rows)
    report(k+" retrospective",a)
    report(k+" nearby only",a[a[:,3]>0])
    for i in range(len(triples)):
        others = np.delete(triples,i,axis=0)
        print(k,i,"closest hand R2",round(norm(others[:,1,:2]-x[i,1,:2]).min(),1))


if __name__=="__main__":
    for key in ladder.phase.MAPS:
        hand(key)
        replay(key)
        season_check(key)
        retrospective(key)
