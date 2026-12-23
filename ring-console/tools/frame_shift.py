"""Registration sensitivity without refitting on revealed centers. Private harness."""
import numpy as np
from replay import combined_field,side_rank,transfer_field,alignment
from replay.recent_heading import score,norm
if __package__:
    from . import profile_ladder as ladder,outward_probe
else:
    import profile_ladder as ladder,outward_probe


def forecast(k,t,x,s):
    b = np.vstack(transfer_field.banks(k,s))
    z = combined_field.predict(k,t,x,s)
    if t==3:
        if k=="SP":
            z = side_rank.predict(x,z,s)
        z = outward_probe.extend(b,x,outward_probe.adjust(k,b,x,z))
    return list(ladder.phase.options(b,x,z,t))[ladder.INDEX[k,t]]


def evaluate(k,t,s):
    bank,x,y,ref,_ = next(ladder.phase.batches(k,t,s))
    baseline = list(ladder.phase.options(bank,x,ref,t))[ladder.INDEX[k,t]]
    # Test coherent offsets, not independent center noise. Undo after prediction.
    offsets = np.array([[0,0,0],[1,.5,0],[-1,-.5,0],[2,1,0],[-2,-1,0]])
    pairs = x[None]+offsets[:,None,None]
    calls = forecast(k,t,pairs.reshape(-1,2,3),s).reshape(len(offsets),len(x),3)
    calls -= offsets[:,None]
    np.testing.assert_allclose(calls[0],baseline,atol=1e-5)
    # True radius only as a post-reveal diagnostic; centers stay locked.
    known = baseline.copy()
    known[:,2] = y[:,2]
    return np.column_stack([score(c,y) for c in [*calls,known]]+[norm(calls[1,:,:2]-baseline[:,:2])])


def run(k,t):
    for label,sets in (("S31",ladder.TEST[:2]),("hand",ladder.TEST[2:])):
        a = np.vstack([evaluate(k,t,s) for s in sets])
        print(k,t,label,len(a),(a[:,:6].mean(0)*100).round(3),
              "med/max shift",np.percentile(a[:,-1],[50,100]).round(2),
              "cross 80",np.count_nonzero((a[:,0]>=.8)!=(a[:,1]>=.8)),flush=True)


def smoothed(k,t,s):
    _,x,y,ref,_ = next(ladder.phase.batches(k,t,s))
    # Compare each center with an identical stencil translated by (1,.5).
    grid = np.array([[0,0,0],[2,0,0],[-2,0,0],[0,2,0],[0,-2,0]])
    offsets = np.vstack([grid,grid+[1,.5,0]])
    shifted = (x[None]+offsets[:,None,None]).reshape(-1,2,3)
    calls = forecast(k,t,shifted,s).reshape(10,len(x),3)-offsets[:,None]
    mean = calls.reshape(2,5,len(x),3).mean(1)
    np.testing.assert_allclose(calls[0],ref,atol=1e-5)
    return np.column_stack([score(calls[0],y),score(mean[0],y),
                            norm(calls[0,:,:2]-calls[5,:,:2]),
                            norm(mean[0,:,:2]-mean[1,:,:2])])


def report(k,t):
    a,b,h = [smoothed(k,t,s) for s in ladder.TEST]
    for label,r in (("S31",np.vstack([a,b])),("latest",b),("hand",h)):
        print(k,t,label,ladder.summary(r[:,0]),ladder.summary(r[:,1]),
              "max shift",r[:,2:].max(0).round(2),flush=True)

if __name__=="__main__":
    for mid in alignment.REFERENCES:
        print(alignment.audit(mid)["summary"])
    for key in ladder.INDEX:
        run(*key)
        if key[1]==3:
            report(*key)
