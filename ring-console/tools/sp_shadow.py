"""Storm Point R3 shadow, paired with the original research call. Private harness."""
import numpy as np
from replay import combined_field,side_rank,transfer_field,transfer_check
from replay.recent_heading import norm,score
if __package__:
    from . import chord_probe,outward_probe
else:
    import chord_probe,outward_probe


def forecast(pairs,split="gameplay"):
    """Measured R1 and R2 on 1355 panel. Returns [match, primary/core/combined, x/y/r]."""
    x = np.asarray(pairs,float)
    if x.ndim!=3 or x.shape[1:]!=(2,3):
        raise ValueError("Require only measured R1 and R2")
    bank = np.vstack(transfer_field.banks("SP",split))
    initial = side_rank.predict(x,combined_field.predict("SP",3,x,split),split)
    z = outward_probe.extend(bank,x,outward_probe.adjust("SP",bank,x,initial))
    _,_,core,both = chord_probe.variants("SP",bank,x,z)
    calls = np.stack([z,core,both],1)
    if not np.all(norm(calls[:,:,:2]-x[:,None,1,:2])+calls[:,:,2]<=x[:,None,1,2]+1e-6):
        raise ValueError("Prediction outside observed R2")
    return calls


def stress(split,scale=2.):
    _,pairs,y = zip(*transfer_check.inputs("SP",3,split))
    x = np.array(pairs,float)
    rng = np.random.default_rng(887+len(x))
    noise = rng.uniform(-scale,scale,(8,len(x),2,2))
    offsets = np.concatenate([np.zeros_like(noise[:1]),noise,-noise])
    tests = np.broadcast_to(x,(len(offsets),*x.shape)).copy()
    tests[:,:,:,:2] += offsets
    calls = np.concatenate([forecast(chunk,split) for chunk in
                            np.array_split(tests.reshape(-1,2,3),len(tests))])
    calls = calls.reshape(len(tests),len(x),3,3)
    np.testing.assert_allclose(calls[0],forecast(x,split),atol=1e-7,rtol=0)
    return np.array([[score(c,y) for c in test.transpose(1,0,2)] for test in calls])


def source_check(split):
    from unittest.mock import patch
    _,pairs,y = zip(*transfer_check.inputs("SP",3,split))
    public,extra = transfer_field.banks("SP",split)
    rows = []
    for h in (extra,extra[:0]):
        with patch.object(transfer_field,"banks",return_value=(public,h)):
            calls = forecast(pairs,split)
        rows.extend([score(c,y) for c in calls.transpose(1,0,2)])
    return np.column_stack(rows)


def report(label,a):
    print(label,"clean",[chord_probe.origin.ladder.summary(c) for c in a[0]])
    noisy = a[1:]
    delta = 100*(noisy[:,2]-noisy[:,0]).mean(1)
    print("noisy mean",100*noisy.mean((0,2)),"range",delta.min(),delta.max(),
          "better",sum(delta>0),"hits",(noisy>=.8).sum(2).mean(0),
          "severe",(noisy<.3).sum(2).mean(0),flush=True)


if __name__=="__main__":
    sources = [source_check(s) for s in chord_probe.origin.ladder.TEST]
    for a in (np.vstack(sources[:2]),*sources):
        print("all/public only",[chord_probe.origin.ladder.summary(c) for c in a.T])
    first,second,hand = [stress(s) for s in chord_probe.origin.ladder.TEST]
    report("S31",np.concatenate([first,second],axis=2))
    report("latest",second)
    report("hand",hand)
