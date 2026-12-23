"""Private replay. Use only complete measured triples; no imputed rounds."""
import json
from pathlib import Path
import numpy as np
from replay import season_priority as pr,transfer_field
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder,frame_shift
else:
    import profile_ladder as ladder,frame_shift


def collect(k,t):
    rows = [r for r in pr.read(pr.HAND) if (r["key"],r["target"])==(k,t)]
    n = len(rows)
    for file in sorted(Path("replay/manual_calls").glob(f"*-r{t}.json")):
        r = json.loads(file.read_text(encoding="utf-8-sig"))
        if r["map"]==k and r.get("actual") is not None:
            rows.append(r)
    names = [r["name"] for r in rows]
    a = np.asarray([[*r["inputs"],r["actual"]] for r in rows],float)
    assert a.shape==(len(names),3,3) and len(set(names))==len(a)
    assert np.isfinite(a).all() and (np.diff(a[:,:,2],axis=1)<0).all()
    dist = norm(a[:,None,:,:2]-a[None,:,:,:2]).max(2)
    assert (dist[np.triu_indices(len(a),1)]>5).all()
    return a,n


def update(bank,x,z,t,extra,*,verified_split=False):
    if not len(extra):
        return np.repeat(z[:,None],5,axis=1)
    p = x[:,1,:2]
    v = z[:,:2]-p
    d = norm(p[:,None]-extra[:,1,:2])
    # Fail closed for near-duplicate input pairs.
    if not verified_split and np.any((d<=3)&(norm(x[:,None,0,:2]-extra[:,0,:2])<=3)):
        raise ValueError("Overlapping pair")
    q = bank[:,t-2,:2]
    moves = unit(bank[:,t-1,:2]-q)
    fresh = unit(extra[:,2,:2]-extra[:,1,:2])
    out = [z]
    for radius in (40,80):
        old = np.maximum(0,1-(norm(p[:,None]-q)/radius)**2)**2
        recent = np.maximum(0,1-(d/radius)**2)**2
        base = .5+old.sum(1,keepdims=True)
        direction = old@moves/base
        for weight in (1,4):
            new = (old@moves+weight*recent@fresh)/(base+weight*recent.sum(1,keepdims=True))
            revised = unit(unit(v)+.5*(new-direction))
            call = z.copy()
            active = (recent.sum(1)>0)&(norm(revised)>.9)
            call[active,:2] = (p+norm(v)[:,None]*revised)[active]
            out.append(call)
    result = np.stack(out,1)
    np.testing.assert_allclose(norm(result[:,:,:2]-p[:,None]),np.repeat(norm(v)[:,None],5,1),atol=1e-6)
    return result


def scores(calls,y):
    return np.column_stack([score(c,y) for c in calls.transpose(1,0,2)])


def run(k,t):
    extra,n = collect(k,t)
    x,y = extra[:,:2],extra[:,2]
    z = frame_shift.forecast(k,t,x,"gameplay")
    print(k,t,"hand by training cutoff",*[ladder.summary(score(
        frame_shift.forecast(k,t,x,s),y)) for s in ladder.TEST],flush=True)
    bank = np.vstack(transfer_field.banks(k,"gameplay"))
    loo = np.vstack([scores(update(bank,x[i:i+1],z[i:i+1],t,np.delete(extra,i,axis=0)),y[i:i+1])
                     for i in range(len(x))])
    print(k,t,flush=True)
    def report(name,a):
        print(name,*[ladder.summary(v) for v in a.T],"active",sum(abs(a[:,0]-a[:,-1])>1e-7),flush=True)
    report("hand LOO",loo)
    if len(extra)>n:
        report("later from older only",scores(update(bank,x[n:],z[n:],t,extra[:n]),y[n:]))
    def replay(s):
        rows = []
        for b,q,truth,ref,_ in ladder.phase.batches(k,t,s):
            base = list(ladder.phase.options(b,q,ref,t))[ladder.INDEX[k,t]]
            rows.append(scores(update(b,q,base,t,extra),truth))
        return np.vstack(rows)
    test = np.vstack([replay(s) for s in ladder.TEST[:2]])
    report("S31",test)
    report("mixed",np.vstack([test]+[replay(s) for s in ("S30S1",*ladder.phase.TRAIN)]))


def forward(k,t,s="S31S2"):
    # Reserve the most recent prior public split. Keep tournament pool fixed.
    from replay import forward_data
    from unittest.mock import patch
    public,tournament = transfer_field.banks(k,s)
    paths,_,_,aliases = forward_data._snapshot(k)
    earlier = set(forward_data.TRAIN_FOR[s][:-1])
    prior = paths[[bool(a) and a<=earlier for a in aliases]]
    old = np.vstack([prior,tournament])
    current = np.vstack([public,tournament])
    extra = current[~np.any(np.all(current[:,None]==old,axis=(2,3)),axis=1),t-3:t]
    assert len(current)==len(old)+len(extra)
    _,x,y,_,_ = next(ladder.phase.batches(k,t,s))
    with patch.object(transfer_field,"banks",return_value=(prior,tournament)):
        control = frame_shift.forecast(k,t,x,s)
    refit = frame_shift.forecast(k,t,x,s)
    # Distinct paths can share almost identical observed pairs.
    observed = paths[[s in a for a in aliases]]
    assert not np.any(np.all(current[:,None]==observed,axis=(2,3)))
    a = scores(update(old,x,control,t,extra,verified_split=True),y)
    print(k,t,s,len(extra),"no update, 40x1/4, 80x1/4, full refit",
          *[ladder.summary(v) for v in a.T],ladder.summary(score(refit,y)),flush=True)

if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
        forward(*key,"S31S1")
        forward(*key)
