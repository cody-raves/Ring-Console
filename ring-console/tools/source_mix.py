"""Ablate S30 tournament provenance without changing forecast architecture."""
from unittest.mock import patch
import numpy as np
from replay import combined_field, side_rank, transfer_check, transfer_field, forward_data
from replay.recent_heading import score, norm
if __package__:
    from . import outward_probe, profile_ladder as ladder
else:
    import outward_probe, profile_ladder as ladder


def forecast(k, t, split, x, public, extra):
    bank = np.vstack([public, extra])
    with patch.object(transfer_field, "banks", return_value=(public, extra)):
        z = combined_field.predict(k,t,x,split)
        if t == 3:
            if k == "SP":
                z = side_rank.predict(x,z,split)
            z = outward_probe.extend(bank,x,outward_probe.adjust(k,bank,x,z))
        call = next(c for i,c in enumerate(ladder.phase.options(bank,x,z,t))
                    if i == ladder.INDEX[k,t])
    assert np.all(norm(call[:,:2]-x[:,1,:2])+call[:,2] <= x[:,1,2]+1e-6)
    return call


def compare(k,t,split):
    public,extra = transfer_field.banks(k,split)
    paths,_,_,aliases = forward_data._snapshot(k)
    league = paths[[s=={"PL"} for s in aliases]]
    playoffs = paths[[s=={"Playoffs"} for s in aliases]]
    _,pairs,actual = zip(*transfer_check.inputs(k,t,split))
    x = np.asarray(pairs)
    calls = [forecast(k,t,split,x,public,b) for b in (extra,extra[:0],league,playoffs)]
    # Paired impact of nudging toward / away from the public-only fit.
    p = x[:,1,:2]
    for alpha in (.25,-.25):
        v = calls[0][:,:2]-p + alpha*(calls[1][:,:2]-calls[0][:,:2])
        room = x[:,1,2]-calls[0][:,2]
        calls.append(np.c_[p+v/np.maximum(1.,norm(v)/room)[:,None],calls[0][:,2]])
    return np.column_stack([score(c,actual) for c in calls])


def matched(k,t,split,repeats=12):
    public,extra = transfer_field.banks(k,split)
    _,pairs,actual = zip(*transfer_check.inputs(k,t,split))
    x = np.asarray(pairs)
    reference = score(forecast(k,t,split,x,public,extra[:0]),actual)
    rng = np.random.default_rng(628)
    n = round(len(public)*len(extra)/(len(public)+len(extra)))
    deltas = []
    for _ in range(repeats):
        a = public[np.sort(rng.choice(len(public),len(public)-n,replace=False))]
        b = extra[np.sort(rng.choice(len(extra),n,replace=False))]
        assert len(a)+len(b)==len(public)
        deltas.append(score(forecast(k,t,split,x,a,b),actual)-reference)
    return np.array(deltas)


def main():
    for k,t in ladder.INDEX:
        delta = 100*np.hstack([matched(k,t,s) for s in ladder.TEST[:2]]).mean(1)
        print(k,t,"equal size pp",delta.round(2),delta.mean())
        first,second,hand = [compare(k,t,s) for s in ladder.TEST]
        public = np.vstack([first,second])
        print(k,t,"first", np.round(100*first.mean(0),2),"second", np.round(100*second.mean(0),2))
        for a in (public,hand):
            print(" ".join("%.3f/%d/%d"%tuple(ladder.summary(c)[1:]) for c in a.T))
        print("pass", [i for i in range(1,6) if all(ladder.phase.guard(a,i)
                      for a in (first,second,public,hand))],flush=True)


if __name__=="__main__":
    main()
