"""Offline: score proposed centers by a historical late-ring likelihood ratio."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def density_at(d, scale):
    # Empirical radial distribution with reflection at zero. Divide by
    # circumference so that equal area, not equal radial width, is neutral.
    bins = np.linspace(0,2,401)
    h = .12
    r = scale[:,None]
    density = (np.exp(-.5*((bins-r)/h)**2)+np.exp(-.5*((bins+r)/h)**2)).mean(0)
    value = np.interp(d,bins,density,right=0)/np.maximum(.12,d)
    value *= np.exp(-.5*(np.maximum(0,d-1)/.04)**2)
    return value


def options(bank,x,z,t,revealed=None):
    p = x[:,1,:2]
    v = z[:,:2]-p
    side = v[:,::-1]*[-1,1]
    theta = np.deg2rad(np.arange(-90,91,10))
    headings = np.cos(theta)[:,None]*v[:,None]+np.sin(theta)[:,None]*side[:,None]
    candidates = p[:,None]+headings
    yield z
    for late in range(t,5):
        end = bank[:,late,:2]
        scale = norm(end-bank[:,t-1,:2])/(bank[:,t-1,2]-bank[:,late,2])
        r = z[:,2]-np.median(bank[:,late,2])
        # Correct for exposure across the proposed arc
        # given the observed parent. Ignore unreachable historical circles.
        reach = x[:,1,2:]-np.median(bank[:,late,2])
        possible = norm(end-p[:,None])<=reach
        if revealed is None:
            d = norm(candidates[:,:,None]-end)/r[:,None,None]
            density = .05+density_at(d,scale)
        else:
            # Diagnostic only: replace the bank of possible locations with
            # the measured later center. Keep the fitted displacement law.
            actual = revealed[:,late,:2]
            d = norm(candidates-actual[:,None])/r[:,None]
            density = .05+density_at(d,scale)[:,:,None]
            possible = np.ones((len(x),1),bool)
        exposure = density.mean(1,keepdims=True)
        for ratio in ((False,True) if revealed is None else (False,True,"strong")):
            votes = density/(exposure if ratio else 1)
            support = 1+(votes*possible[:,None]).sum(2)
            if ratio=="strong":
                support = np.maximum(1e-10,density[:,:,0]-.05)**2
            for spread in (20,45):
                w = support*np.exp(-.5*(theta/np.deg2rad(spread))**2)
                w /= w.sum(1,keepdims=True)
                direction = unit((w[...,None]*headings).sum(1))
                call = np.c_[p+norm(v)[:,None]*direction,z[:,2]]
                np.testing.assert_allclose(norm(call[:,:2]-p),norm(v),atol=1e-6)
                yield call


def evaluate(k,t,s,diagnostic=False):
    if diagnostic:
        from replay import forward_data
        paths,_,categories = forward_data.full(k)
        selected = paths[np.array(categories)==s]
    rows = []
    offset = 0
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = next(c for i,c in enumerate(ladder.phase.options(bank,x,z,t))
                   if i==ladder.INDEX[k,t])
        truth = None
        if diagnostic:
            truth = selected[offset:offset+len(x)]
            np.testing.assert_allclose(truth[:,t-3:t-1],x)
            np.testing.assert_allclose(truth[:,t-1],y)
            offset += len(x)
        rows.append(np.column_stack([score(c,y) for c in options(bank,x,ref,t,truth)]))
    if diagnostic:
        assert offset==len(selected)
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    choice = 1+int(dev.mean(0)[1:].argmax())
    print(k,t,choice,"dev",(dev.mean(0)*100).round(3),flush=True)
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for name,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(name,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),flush=True)


def hindsight(k,t):
    a = np.vstack([evaluate(k,t,s,True) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2])])
    print(k,t,"after reveal only", (100*a.mean(0)).round(3),flush=True)


if __name__=="__main__":
    for target in (3,4):
        for key in ladder.phase.MAPS:
            run(key,target)
            hindsight(key,target)
