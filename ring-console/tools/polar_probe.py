"""R3 radial robustness and angular analogues on the private replay harness."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import central_band as cb
else:
    import central_band as cb


def lateral(v):
    return np.c_[-v[:,1],v[:,0]]


def options(b,x,z):
    p = x[:,1,:2]-677.5
    q = b[:,1,:2]-677.5
    move = b[:,2,:2]-b[:,1,:2]
    ref = z[:,:2]-x[:,1,:2]
    room = x[:,1,2]-z[:,2]
    yield z
    # Compare a local field expressed in each example's radial frame
    # to the identical vote in global coordinates.
    up,uq = unit(p),unit(q)
    radial = (move*uq).sum(1)
    side = (move*lateral(uq)).sum(1)
    for scale in (25.,60.):
        dr = (norm(p)[:,None]-norm(q))/scale
        for degrees in (12.,40.):
            w = np.exp(-.5*dr**2+(up@uq.T-1)/np.deg2rad(degrees)**2)
            w /= .25+w.sum(1,keepdims=True)
            rotated = (w@radial)[:,None]*up+(w@side)[:,None]*lateral(up)
            delta = rotated-w@move
            for gain in (.5,-.5):
                v = ref+gain*delta
                v /= np.maximum(1,norm(v)/room)[:,None]
                yield np.c_[x[:,1,:2]+v,z[:,2]]


def replay(k,s):
    rows = []
    for b,x,y,z,_ in cb.ladder.phase.batches(k,3,s):
        p = x[:,1,:2]
        core = cb.core(b,x,z) if k=="SP" else z
        calls = list(options(b,x,core))
        if k=="SP":
            wide = list(cb.options(b,x,z))[5]
            calls.extend(np.where((norm(p-677.5)<z[:,2]*f)[:,None],wide,z)
                         for f in (0,.8,.9,1,1.1,1.2,1.4))
            np.testing.assert_allclose(calls[0],calls[-4],atol=1e-6)
        for c in calls:
            assert np.all(norm(c[:,:2]-p)+c[:,2]<=x[:,1,2]+1e-6)
        rows.append(np.column_stack([score(c,y) for c in calls]))
    return np.vstack(rows)


def placebo(s):
    rows = []
    for b,x,y,z,_ in cb.ladder.phase.batches("SP",3,s):
        p = x[:,1,:2]
        u = unit(p-677.5)
        v = z[:,:2]-p
        m = (norm(p-677.5)<z[:,2])[:,None]
        radial = u*(v*u).sum(1,keepdims=True)
        scores = [score(z,y),score(cb.core(b,x,z),y)]
        for delta in (.5*radial,.25*v,.5*(v-radial)):
            scores.append(score(np.c_[z[:,:2]-m*delta,z[:,2]],y))
        for distance in (50,100,200):
            for angle in np.arange(8)*np.pi/4:
                offset = distance*np.array([np.cos(angle),np.sin(angle),0.])
                shifted = cb.core(b-offset,x-offset,z-offset)+offset
                scores.append(score(shifted,y))
                fixed = cb.core(b,x,z,origin=677.5+offset[:2])
                scores.append(score(fixed,y))
        rows.append(np.column_stack(scores))
    return np.vstack(rows)


def check_origins():
    ladder = cb.ladder
    groups = [placebo(s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2])]
    for a in (np.vstack(groups),np.vstack(groups[-2:])):
        delta = (a-a[:,:1]).mean(0)*100
        print("baseline/core/radial shrink/isotropic/tangential",[ladder.summary(c) for c in a[:,:5].T])
        for i,label in enumerate(("moving cohort","fixed cohort")):
            shifts = delta[5+i::2]
            print(label,len(a),delta[1],shifts.reshape(3,8).round(3))
            print("shift wins",sum(shifts>delta[1]))


if __name__=="__main__":
    check_origins()
    ladder = cb.ladder
    for k in ("SP","WE"):
        dev = np.vstack([replay(k,s) for s in ladder.phase.TRAIN])
        best = int(dev[:,:9].mean(0).argmax())
        print(k,best,(dev[:,:9].mean(0)*100).round(3))
        first,second,hand = [replay(k,s) for s in ladder.TEST]
        archive = np.vstack([replay(k,"S30S1"),dev,first,second])
        for name,a in (("archive",archive),("S31",np.vstack([first,second])),
                       ("first",first),("latest",second),("hand",hand)):
            print(name,[ladder.summary(c) for c in a[:,[0,best]].T])
            if k=="SP" and name in ("archive","S31"):
                print("boundaries",[ladder.summary(c) for c in a[:,9:].T])
