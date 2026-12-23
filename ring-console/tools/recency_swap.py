"""Compare older vs recent history at fixed size on a later untouched-by-fit split."""
import numpy as np
from replay import forward_data,transfer_field,transfer_check
from replay.recent_heading import score
if __package__:
    from . import source_mix as sm
else:
    import source_mix as sm


def compare(k,t,split,reps=12):
    old,extra = transfer_field.banks(k,"S31S1")
    public,_ = transfer_field.banks(k,split)
    paths,_,_,aliases = forward_data._snapshot(k)
    recent = paths[[s=={"S31S1"} for s in aliases]]
    _,pairs,actual = zip(*transfer_check.inputs(k,t,split))
    x = np.array(pairs)
    def forecast(bank):
        return sm.forecast(k,t,split,x,bank,extra)
    def check(bank):
        calls = forecast(bank)
        return score(calls,actual)
    base = check(old)
    full = check(public)
    added = check(np.vstack([old,recent]))
    rng = np.random.default_rng(921)
    swaps = []
    predictions = []
    for _ in range(reps):
        take = np.sort(rng.choice(len(old),len(old)-len(recent),replace=False))
        same = np.vstack([old[take],recent])
        assert len(same)==len(old)
        pred = forecast(same)
        predictions.append(pred)
        swaps.append(score(pred,actual))
    mean = np.mean(predictions,axis=0)
    assert np.all(np.linalg.norm(mean[:,:2]-x[:,1,:2],axis=1)+mean[:,2]<=x[:,1,2]+1e-6)
    print("averaged",sm.ladder.summary(score(mean,actual)))
    changes = 100*(np.array(swaps)-base).mean(1)
    print(k,t,split,"old/recent/full/extra",len(old),len(recent),len(public),len(extra),
          "old/add/full",[sm.ladder.summary(a) for a in (base,added,full)],
          "swap pp",np.round([changes.mean(),changes.min(),changes.max()],3),
          "better",sum(changes>0),"add wins/losses",sum(added>base),sum(added<base),flush=True)


def recent_ensemble(k,t,split,x,seed=921):
    public,extra = transfer_field.banks(k,split)
    paths,_,_,aliases = forward_data._snapshot(k)
    prior = "S30S2" if split=="S31S1" else "S31S1"
    old = paths[[s=={"S30S1"} for s in aliases]] if split=="S31S1" else transfer_field.banks(k,"S31S1")[0]
    recent = paths[[s=={prior} for s in aliases]]
    keep = max(len(old)-len(recent),round(.25*len(old)))
    rng = np.random.default_rng(seed)
    calls = []
    for _ in range(12):
        take = np.sort(rng.choice(len(old),keep,replace=False))
        calls.append(sm.forecast(k,t,split,x,np.vstack([old[take],recent]),extra))
    return sm.forecast(k,t,split,x,public,extra),np.mean(calls,axis=0)


def verify():
    for split in ("S31S1","S31S2","gameplay"):
        _,pairs,y = zip(*transfer_check.inputs("WE",4,split))
        for seed in (921,922,923):
            ref,alt = recent_ensemble("WE",4,split,np.array(pairs),seed)
            z,c = score(ref,y),score(alt,y)
            print(split,seed,sm.ladder.summary(z),sm.ladder.summary(c),sum(c>z),sum(c<z))


if __name__=="__main__":
    verify()
    for k,t in sm.ladder.INDEX:
        for s in ("S31S2","gameplay"):
            compare(k,t,s)
