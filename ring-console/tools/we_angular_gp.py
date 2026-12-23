"""Predict a distribution over legal movements using a spatial Matern kernel."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from replay.recent_heading import norm, score
if __package__:
    from . import fresh_local as f
else:
    import fresh_local as f


def predict(bank, x, z, t, gated=False):
    p = x[:, 1, :2]
    q = bank[:, t-2, :2]
    room = x[:, 1, 2:] - z[:, 2:]
    v = (bank[:, t-1, :2]-q)/(bank[:, t-2, 2:]-bank[:, t-1, 2:])
    v /= np.maximum(1, norm(v)[:, None])
    base = (z[:, :2]-p)/room
    angle = np.arange(48)*np.pi/24
    grid = np.vstack([np.zeros((1,2)), *[r*np.c_[np.cos(angle),np.sin(angle)]
                                        for r in (.35,.6,.8,.95,1.)]])
    # Conditional kernel mean over a movement histogram; keep separate modes.
    mass = np.exp(-.5*(cdist(v,grid)/.14)**2)
    mass /= mass.sum(1,keepdims=True)
    ratio = np.median(bank[:, t-1, 2]/bank[:, t-2, 2])
    d = np.minimum(1,cdist(grid,grid)*.5*(1-ratio)/ratio)
    area = np.arccos(d)-d*np.sqrt(1-d*d)
    reward = area/(np.pi-area)
    yield z
    for width in (35,85):
        def kernel(a):
            r = np.sqrt(3)*cdist(a,q)/width
            return (1+r)*np.exp(-r)
        w = solve(kernel(q)+.35*np.eye(len(q)),kernel(p).T,assume_a='pos').T
        posterior = np.maximum(0, w@mass)
        posterior /= np.maximum(1e-9,posterior.sum(1,keepdims=True))
        expected = posterior@reward
        winner = grid[expected.argmax(1)]
        smooth = posterior@grid
        # Correct toward a mode rather than the centroid. Compare with
        # a direct prediction and a regularized expected-reward direction.
        anchored = grid[(expected-.2*cdist(base,grid)**2).argmax(1)]
        if gated:
            # Only trust concentrated posterior mass or high expected overlap.
            alt = .75*base+.25*anchored
            steps = [np.where(flag[:,None], alt, base) for flag in
                     (norm(smooth)>.6,expected.max(1)>.65,norm(winner-base)<.4)]
        else:
            steps = (winner, base+.4*(winner-smooth), .75*base+.25*anchored)
        for step in steps:
            step = step/np.maximum(1,norm(step)[:,None])
            yield np.c_[p+room*step,z[:,2]]


def evaluate(t,s,gated=False):
    rows = []
    for b,x,y,ref,flag in f.ladder.phase.batches('WE',t,s):
        if s=='gameplay':
            a,_ = f.collect('WE',t)
            x,y = a[:, :2],a[:,2]
            z = f.frame_shift.forecast('WE',t,x,s)
            flag = np.zeros(len(x),bool)
        else:
            z = list(f.ladder.phase.options(b,x,ref,t))[f.ladder.INDEX['WE',t]]
        calls = list(predict(b,x,z,t,gated))
        for c in calls:
            assert np.all(norm(c[:, :2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-5)
        rows.append(np.column_stack([flag,*[score(c,y) for c in calls]]))
    return np.vstack(rows)


def run(t,gated=False):
    hand = evaluate(t,'gameplay',gated)
    dev = np.vstack([evaluate(t,s,gated) for s in f.ladder.phase.TRAIN])
    choice = 2+dev[:,2:].mean(0).argmax()
    recent = np.vstack([evaluate(t,s,gated) for s in f.ladder.TEST[:2]])
    mixed = np.vstack([recent,dev,evaluate(t,'S30S1',gated)])
    for name,a in [('dev',dev),('hand',hand),('S31',recent),('mixed',mixed),
                   ('mixed conflict',mixed[mixed[:,0]>0])]:
        print(t,name,choice,(100*a[:,1:].mean(0)).round(2),
              [f.ladder.summary(v) for v in a[:,[1,choice]].T],flush=True)


if __name__=='__main__':
    for t in (3,4,5):
        run(t)
