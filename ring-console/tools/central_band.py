"""Map-origin distance bands for central R3, no future rings at inference."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def options(b,x,z):
    p = x[:,1,:2]-677.5
    radius = norm(p)
    room = x[:,1,2]-z[:,2]
    q = b[:,1,:2]-677.5
    r = b[:,2,:2]-677.5
    direction = unit(p)
    old = z[:,:2]-677.5-p
    yield z
    for width in (30.,75.):
        w = np.exp(-.5*((radius[:,None]-norm(q))/width)**2)
        w /= np.maximum(w.sum(1,keepdims=True),1e-8)
        radial = w@((unit(q)*(r-q)).sum(1))
        target = w@norm(r)
        for v in (radial[:,None]*direction, target[:,None]*unit(p+old)-p,
                  old+(radial-(old*direction).sum(1))[:,None]*direction,
                  np.zeros_like(old)):
            for fraction in (.5,1.):
                step = old+fraction*(v-old)
                step /= np.maximum(1,norm(step)/room)[:,None]
                c = np.c_[p+677.5+step,z[:,2]]
                yield np.where((radius<200)[:,None],c,z)


def core(b,x,z,*,origin=677.5):
    # Storm Point only. Scale the boundary by the predicted R3 radius.
    p = x[:,1,:2]-origin
    q = b[:,1,:2]-origin
    w = np.exp(-.5*((norm(p)[:,None]-norm(q))/30)**2)
    w /= np.maximum(w.sum(1,keepdims=True),1e-8)
    radial = w@((unit(q)*(b[:,2,:2]-b[:,1,:2])).sum(1))
    old = z[:,:2]-x[:,1,:2]
    step = old+.5*(radial-(old*unit(p)).sum(1))[:,None]*unit(p)
    step /= np.maximum(1,norm(step)/(x[:,1,2]-z[:,2]))[:,None]
    revised = np.c_[x[:,1,:2]+step,z[:,2]]
    return np.where((norm(x[:,1,:2]-677.5)<z[:,2])[:,None],revised,z)


def check_core(s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches("SP",3,s):
        c = core(b,x,z)
        expected = np.where((norm(x[:,1,:2]-677.5)<z[:,2])[:,None],list(options(b,x,z))[5],z)
        np.testing.assert_allclose(c,expected,atol=1e-7,rtol=0)
        assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-6)
        rows.append(np.column_stack([score(v,y) for v in (z,c,np.rint(z),np.rint(c))]))
    return np.vstack(rows)


def replay(k,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        d = norm(x[:,1,:2]-677.5)
        calls = list(options(b,x,z))
        for c in calls:
            np.testing.assert_array_equal(c[d>=200],z[d>=200])
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-6)
        rows.append(np.column_stack([d]+[score(c,y) for c in calls]))
    return np.vstack(rows)


if __name__=="__main__":
    groups = [check_core(s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
    for a in (np.vstack(groups[:-1]),np.vstack(groups[-3:-1]),*groups):
        d = a[:,1]-a[:,0]
        print("core",[ladder.summary(c) for c in a.T],sum(d>1e-8),sum(d< -1e-8))
    for k in ("SP","WE"):
        dev = np.vstack([replay(k,s) for s in ladder.phase.TRAIN])
        choice = int(dev[:,1:].mean(0).argmax())+1
        print(k,choice-1,(100*dev[:,1:].mean(0)).round(3))
        first,second,hand = [replay(k,s) for s in ladder.TEST]
        s31 = np.vstack([first,second])
        archive = np.vstack([replay(k,"S30S1"),dev,s31])
        for label,a in (("mixed",archive),("S31",s31),("first",first),("latest",second),("hand",hand)):
            print(label,[ladder.summary(c) for c in a[:,[1,choice]].T])
            if label in ("S31","mixed"):
                for lo in (0,100,200,300,400):
                    mask = (a[:,0]>=lo)&(a[:,0]<(lo+100 if lo<400 else np.inf))
                    print(lo,[ladder.summary(c) for c in a[mask][:,[1,choice]].T])
