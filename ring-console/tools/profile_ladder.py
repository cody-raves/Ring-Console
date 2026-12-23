"""Per-profile research scoreboard. Use the private replay environment."""
import json
from functools import lru_cache
import numpy as np
import cv2
from replay import hybrid
from replay.recent_heading import norm, unit, score
if __package__:
    from . import phase_profiles as phase
else:
    import phase_profiles as phase

# Pin the six research controls, independent of future fit() selections.
INDEX = {("WE",3):0, ("SP",3):0,
         ("WE",4):0, ("SP",4):0, ("WE",5):1, ("SP",5):0}
TEST = ("S31S1", "S31S2", "gameplay")


@lru_cache(None)
def surface(size):
    clearance = hybrid.layers("WE")[2].astype(np.float32)
    return cv2.boxFilter(np.minimum(clearance/30, 1), -1, (size, size))


def turns(x, ref):
    """WE R3 only. Compare clearance along both shoulders of a forecast."""
    p = x[:, 1, :2]
    v = ref[:, :2]-p
    side = np.column_stack((-unit(v)[:, 1], unit(v)[:, 0]))
    for size in (51, 121):
        layer = surface(size)
        def sample(sign):
            points = p[:, None]+v[:, None]*np.array([.5, 1., 1.5])[:, None]+sign*30*side[:, None]
            a,b = np.clip(np.rint(points), 0, 1354).astype(int).transpose(2,0,1)
            return layer[b,a]
        contrast = sample(1)-sample(-1)
        for signal in (contrast.mean(1), contrast[:, 2]-contrast[:, 0]):
            for gain in (-.25, .25):
                angle = np.clip(gain*signal, -.25, .25)[:,None]
                new = v*np.cos(angle)+side*norm(v)[:,None]*np.sin(angle)
                np.testing.assert_allclose(norm(new),norm(v),atol=1e-5)
                yield np.c_[p+new,ref[:,2]]


def replay(k,t,s):
    data = phase.batches(k,t,s)
    rows = []
    for bank,x,y,ref,_ in data:
        control = next(c for i,c in enumerate(phase.options(bank,x,ref,t)) if i == INDEX[k,t])
        calls = [control]
        if (k,t) == ("WE",3):
            calls.extend(turns(x, control))
        for c in calls:
            assert np.all(norm(c[:,:2]-x[:,-1,:2])+c[:,2]<=x[:,-1,2]+1e-5)
        rows.append(np.column_stack([score(c,y) for c in calls]))
    return np.vstack(rows)


def summary(a):
    return [len(a),round(float(a.mean()*100),4),int(sum(a>=.8)),int(sum(a<.3))]


def main():
    train = np.vstack([replay("WE",3,s) for s in phase.TRAIN])
    choice = int(train.mean(0).argmax())
    print("WE3 development", choice, (100*train.mean(0)).round(3))
    board = {}
    for (k,t) in INDEX:
        first,second,hand = [replay(k,t,s) for s in TEST]
        groups = dict(S31=np.vstack((first,second)),hand=hand,S31S1=first,S31S2=second)
        board[k+str(t)] = {name:summary(a[:,0]) for name,a in groups.items()}
        if (k,t)==("WE",3):
            for name,a in groups.items():
                print(name,summary(a[:,0]),summary(a[:,choice]),phase.guard(a,choice))
    print(json.dumps(board,sort_keys=True))


if __name__ == "__main__":
    main()
