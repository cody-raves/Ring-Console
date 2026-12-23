"""Paired R3 input stress: perturb observed centers; retain actual labels."""
import numpy as np
from replay import transfer_check, transfer_field
from replay.recent_heading import norm, score
if __package__:
    from . import hit_bounds as hb, source_mix
else:
    import hit_bounds as hb, source_mix


def challenger(k,bank,x,z):
    if k=="WE":
        return hb.shadow_we3(bank,x,z)
    arc = list(hb.long_arc.proposals(bank,x,z))[2]
    terrain = list(hb.terrain_match.calls("SP",bank,x,z))[4]
    return hb.agreement(x,z,arc,terrain)


def stress(k,s):
    public,extra = transfer_field.banks(k,s)
    bank = np.vstack([public,extra])
    _,pairs,truth = zip(*transfer_check.inputs(k,3,s))
    x = np.asarray(pairs)
    rng = np.random.default_rng(887+len(x))
    shifts = rng.uniform(-1.,1.,(8,len(x),2,2))
    offsets = np.concatenate([np.zeros_like(shifts[:1]),shifts,-shifts])
    tests = np.broadcast_to(x,(len(offsets),*x.shape)).copy()
    tests[:,:,:,:2] += offsets
    rows = []
    for chunk in np.array_split(tests.reshape(-1,2,3),max(1,len(tests)*len(x)//180)):
        z = source_mix.forecast(k,3,s,chunk,public,extra)
        c = challenger(k,bank,chunk,z)
        np.testing.assert_allclose(norm(c[:,:2]-chunk[:,1,:2]),norm(z[:,:2]-chunk[:,1,:2]))
        rows.append(np.stack([z,c],axis=1))
    calls = np.concatenate(rows).reshape(len(tests),len(x),2,3)
    # Average symmetric perturbations as a separate smoothing experiment.
    mean = calls[1:].mean(0)
    assert np.all(norm(mean[:,:,:2]-x[:,None,1,:2])+mean[:,:,2]<=x[:,None,1,2]+1e-6)
    print(k,s,"averaged",[hb.ladder.summary(score(c,truth)) for c in mean.transpose(1,0,2)])
    return np.array([[score(a,truth) for a in run.transpose(1,0,2)] for run in calls])


def report(label,a):
    print(label,"clean",[hb.ladder.summary(c) for c in a[0]])
    noisy = a[1:]
    delta = np.diff(noisy.mean(2),axis=1).ravel()*100
    print("stress", (noisy.mean((0,2))*100).round(3), "delta range",delta.min(),delta.max(),
          "hits",(noisy>=.8).sum(2).mean(0),"severe",(noisy<.3).sum(2).mean(0),flush=True)


if __name__=="__main__":
    for k in ("WE","SP"):
        archive = []
        for s in ("S30S1",*hb.ladder.phase.TRAIN,*hb.ladder.TEST[:2]):
            for b,x,y,z,_ in hb.ladder.phase.batches(k,3,s):
                c = challenger(k,b,x,z)
                archive.append(np.column_stack([score(z,y),score(c,y)]))
        print(k,"archive",[hb.ladder.summary(c) for c in np.vstack(archive).T],flush=True)
        first,second,hand = [stress(k,s) for s in hb.ladder.TEST]
        report(k+" S31",np.concatenate([first,second],axis=2))
        report(k+" hand",hand)
