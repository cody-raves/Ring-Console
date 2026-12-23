"""R3 angular median of historical turns for long pulls after near-tangent R2."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def eligible(x,z):
    p = x[:,1,:2]
    return ((norm(p-x[:,0,:2]) >= .95*(x[:,0,2]-x[:,1,2])) &
            (norm(z[:,:2]-p) > .65*(x[:,1,2]-z[:,2])))


def angle(v):
    return np.arctan2(v[...,1],v[...,0])


def proposals(b,x,z,consensus=False):
    yield z
    p = x[:,1,:2]
    q = b[:,1,:2]
    v = z[:,:2]-p
    mask = eligible(x,z)
    hist = b[:,2,:2]-q
    dist = norm(p[:,None]-q)
    w = np.exp(-.5*(dist/55)**2)
    # Historical headings directly or transported by radial/approach angle.
    for current,prior in ((np.zeros(len(x)), np.zeros(len(q))),
                          (angle(p-677.5),angle(q-677.5)),
                          (angle(p-x[:,0,:2]),angle(q-b[:,0,:2]))):
        residual = (angle(hist)-prior)[None,:]-(angle(v)-current)[:,None]
        residual = np.arctan2(np.sin(residual),np.cos(residual))
        weight = w*np.maximum(0.,np.cos(residual))
        order = np.argsort(residual,axis=1)
        cumulative = np.take_along_axis(weight,order,axis=1).cumsum(axis=1)
        med = np.argmax(cumulative>=.5*cumulative[:,-1:],axis=1)
        row = np.arange(len(x))
        turn = residual[row,order[row,med]]
        if consensus:
            # Require at least three effective examples, 75% on one side.
            total = weight.sum(1)
            enough = total**2 >= 3*(weight**2).sum(1)
            agree = (weight*(residual*turn[:,None]>0)).sum(1) >= .75*total
            turn = np.where(enough & agree,turn,0.)
        # Shrink when support is weak; cap at 10 degrees.
        turn = np.clip(turn*.4*weight.sum(1)/(1+weight.sum(1)),-np.pi/18,np.pi/18)
        c = z.copy()
        theta = angle(v)+turn
        c[mask,:2] = p[mask]+norm(v[mask])[:,None]*np.c_[np.cos(theta),np.sin(theta)][mask]
        np.testing.assert_array_equal(c[~mask],z[~mask])
        np.testing.assert_allclose(norm(c[:,:2]-p),norm(v),atol=1e-6)
        yield c


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        original = list(proposals(b,x,z))
        gated = list(proposals(b,x,z,True))
        rows.append(np.column_stack([eligible(x,z),*[score(c,y) for c in original+gated[1:]]]))
    return np.vstack(rows)


def main():
    for k in ("WE","SP"):
        hand = evaluate(k,"gameplay")
        subset = hand[hand[:,0]>0,1:]
        i = int(np.argmax(subset[:,1:4].mean(0)))+1
        print(k,"hand",len(subset),"best challenger",i,100*subset.mean(0),flush=True)
        groups = [evaluate(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2])]
        for label,a in (("mixed",np.vstack(groups)),("S31",np.vstack(groups[-2:])),
                        ("first",groups[-2]),("second",groups[-1]),("hand",hand)):
            delta = a[:,4+i]-a[:,1]
            samples = np.random.default_rng(557).choice(delta,(5000,len(a)))
            print(label,int(a[:,0].sum()),"gated changes",sum(abs(delta)>1e-8),
                  [ladder.summary(c) for c in a[:,[1,1+i,4+i]].T],
                  np.percentile(samples.mean(1)*100,[2.5,97.5]).round(3),flush=True)


if __name__=="__main__":
    main()
