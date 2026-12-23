"""Test transverse versus radial correlations between nearby historical pulls."""
import numpy as np
from scipy.linalg import solve
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def fields(bank,p,t,width):
    q = bank[:,t-2,:2]
    moves = unit(bank[:,t-1,:2]-q)
    # Rotating a gradient field by 90 degrees gives a divergence-free field.
    # Fit both to the very same directions for a paired spatial contrast.
    def kernel(a):
        d = (a[:,None]-q)/width
        m = np.eye(2)-d[..., :,None]*d[..., None,:]
        m *= np.exp(-.5*(d*d).sum(2))[...,None,None]
        return m.transpose(0,2,1,3).reshape(2*len(a),-1)
    def rotate(v):
        return np.c_[-v[:,1],v[:,0]]
    mat = kernel(q)
    mat.flat[::len(mat)+1] += .35
    rhs = np.column_stack([moves.ravel(),-rotate(moves).ravel()])
    g,h = (kernel(p)@solve(mat,rhs,assume_a="pos")).T
    return g.reshape(-1,2),rotate(h.reshape(-1,2))


def options(bank,x,control,t):
    yield control
    p = x[:,1,:2]
    v = control[:,:2]-p
    for width in (30.,65.,140.):
        g,h = fields(bank,p,t,width)
        for correction in (h,h-g,g-h):
            for gain in (.4,.1,.025):
                direction = unit(v)+gain*correction
                direction = np.where((norm(direction)<1e-8)[:,None],v,direction)
                yield np.c_[p+norm(v)[:,None]*unit(direction),control[:,2]]


def replay(k,t,s,short=False):
    rows = []
    for bank,x,y,ref,_ in ladder.phase.batches(k,t,s):
        z = next(c for i,c in enumerate(ladder.phase.options(bank,x,ref,t))
                 if i==ladder.INDEX[k,t])
        calls = list(options(bank,x,z,t))
        if short:
            mask = norm(z[:,:2]-x[:,1,:2]) <= .5*(x[:,1,2]-z[:,2])
            calls = [np.where(mask[:,None],c,z) for c in calls]
        for c in calls:
            np.testing.assert_allclose(norm(c[:,:2]-x[:,1,:2]),norm(z[:,:2]-x[:,1,:2]),atol=1e-6)
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-5)
        rows.append(np.column_stack([score(c,y) for c in calls]))
    return np.vstack(rows)


def evaluate(k,t):
    dev = np.vstack([replay(k,t,s) for s in ladder.phase.TRAIN])
    choice = int(dev.mean(0).argmax())
    original = np.r_[0,1:dev.shape[1]:3]
    print(k,t,choice,dev.mean(0)[[0,choice]].round(5),
          "original",dev[:,original].mean(0).argmax(),flush=True)
    first,second,hand = [replay(k,t,s) for s in ladder.TEST]
    archive = np.vstack([replay(k,t,"S30S1"),dev,first,second])
    for name,a in (("archive",archive),("S31",np.vstack([first,second])),
                   ("first",first),("latest",second),("hand",hand)):
        print(name,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),ladder.phase.guard(a,choice),flush=True)


def short_check(t,choice):
    def group(*splits):
        return np.vstack([replay("WE",t,s,True) for s in splits])[:,[0,choice]]
    first,second,hand = [group(s) for s in ladder.TEST]
    archive = np.vstack([group("S30S1",*ladder.phase.TRAIN),first,second])
    for label,a in (("archive",archive),("S31",np.vstack([first,second])),
                    ("latest",second),("hand",hand)):
        print("short",t,label,[ladder.summary(c) for c in a.T],ladder.phase.guard(a,1))


if __name__=="__main__":
    for t in (3,4,5):
        for k in ("WE","SP"):
            evaluate(k,t)
    short_check(3,5)
    short_check(4,25)
    short_check(4,26)
