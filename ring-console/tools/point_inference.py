"""Separate exact-location inference from changing the synthetic incoming vector."""
from unittest.mock import patch
import numpy as np
from replay import grid_train, resolution_check, transfer_field, combined_field, side_rank, transfer_check
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder, outward_probe
else:
    import profile_ladder as ladder, outward_probe


def direct(k,t,b,x,threshold,measured=False):
    if measured:
        z = transfer_field.full(k,t,b,x)
    else:
        v,ratio = grid_train._cells(k,t,b,x[:,1,:2])
        v = v.astype(float)/127.
        v /= np.maximum(1.,norm(v)[:,None])
        r = x[:,1,2:]
        z = np.c_[x[:,1,:2]+v*r*(1-ratio),r*ratio]
    return z,z,np.zeros(len(x),bool)


def check(k,t,s):
    _,pairs,actual = zip(*transfer_check.inputs(k,t,s))
    x = np.asarray(pairs)
    bank = np.vstack(transfer_field.banks(k,s))
    def predict():
        z = combined_field.predict(k,t,x,s)
        if t == 3:
            if k == "SP":
                z = side_rank.predict(x,z,s)
            z = outward_probe.extend(bank,x,outward_probe.adjust(k,bank,x,z))
        return next(c for i,c in enumerate(ladder.phase.options(bank,x,z,t)) if i==ladder.INDEX[k,t])
    ref = predict()
    calls = [ref]
    for measured in (False,True):
        with patch.object(resolution_check,"predict",lambda *a:direct(*a,measured=measured)):
            call = predict()
        np.testing.assert_allclose(call[:,2],ref[:,2])
        assert np.all(norm(call[:,:2]-x[:,1,:2])+call[:,2]<=x[:,1,2]+1e-6)
        calls.extend([call,(call+ref)/2])
    # Exploratory sensitivity after inspecting the two manual R3 replays.
    for call in (calls[1],calls[3]):
        agree = norm(call[:,:2]-ref[:,:2]) <= .1*ref[:,2]
        calls.append(np.where(agree[:,None], (ref+call)/2, ref))
    return np.column_stack([score(c,actual) for c in calls])


def combined_we4():
    if __package__:
        from . import local_reliability
    else:
        import local_reliability
    for s in ("S30S1", *ladder.phase.TRAIN, *ladder.TEST):
        rows = []
        for bank,x,y,ref,_ in ladder.phase.batches("WE",4,s):
            direct_call = transfer_field.full("WE",4,bank,x)
            agree = norm(direct_call[:,:2]-ref[:,:2]) <= .1*ref[:,2]
            blend = np.where(agree[:,None], (ref+direct_call)/2, ref)
            def adjust(z):
                return next(c for i,c in enumerate(local_reliability.candidates(bank,x,z,4)) if i==3)
            rows.append(np.column_stack([score(c,y) for c in (ref,adjust(ref),blend,adjust(blend))]))
        yield np.vstack(rows)


def report_we4():
    groups = list(combined_we4())
    for a in (np.vstack(groups[:-1]),np.vstack(groups[4:6]),*groups[4:]):
        print([ladder.summary(c) for c in a.T],ladder.phase.guard(a,3))


if __name__ == "__main__":
    report_we4()
    for k,t in ladder.INDEX:
        first,second,hand = [check(k,t,s) for s in ladder.TEST]
        public = np.vstack([first,second])
        print(k,t,flush=True)
        for a in (public,hand):
            print(" ".join("%.3f/%d/%d"%tuple(ladder.summary(c)[1:]) for c in a.T))
        print("pass", [i for i in range(1,7) if all(ladder.phase.guard(a,i)
                      for a in (first,second,public,hand))],flush=True)
