"""Fade SP R3 destination vote near the two-destination cutoff, private replay."""
import numpy as np
from replay import gap_travel_check,combined_field,side_rank,transfer_field,grid_learning_curve
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder,outward_probe
else:
    import profile_ladder as ladder,outward_probe


def options(b,x,init):
    p = x[:,1,:2]
    v = init[:,:2]-p
    revised = outward_probe.adjust("SP",b,x,init)
    room = x[:,1,2:]-init[:,2:]
    slack = room-norm(b[None,:,2,:2]-p[:,None])
    margin = np.partition(slack,-2,axis=1)[:,-2]
    yield outward_probe.extend(b,x,revised)
    for width in (2,5,10):
        weight = np.clip(margin/width,0,1)[:,None]
        call = init.copy()
        call[:,:2] = p+unit(v+weight*(revised[:,:2]-init[:,:2]))*norm(v)[:,None]
        yield outward_probe.extend(b,x,call)


def evaluate(s):
    rows = []
    for b,x,y in gap_travel_check.cases("SP",3,s):
        if s in ladder.TEST:
            b = np.vstack(transfer_field.banks("SP",s))
            init = side_rank.predict(x,combined_field.predict("SP",3,x,s),s)
        else:
            init = grid_learning_curve.estimate("SP",3,b,x)
        rows.append(np.column_stack([score(z,y) for z in options(b,x,init)]))
    return np.vstack(rows)


if __name__=="__main__":
    dev = np.vstack([evaluate(s) for s in ladder.phase.TRAIN])
    first,second,hand = [evaluate(s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate("S30S1"),dev,test])
    for name,a in (("dev",dev),("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(name,*[ladder.summary(v) for v in a.T],np.sum(abs(a-a[:,0:1])>1e-6,0))
