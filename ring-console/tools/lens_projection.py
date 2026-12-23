"""Project a one-step forecast onto feasible histories; private replay."""
import numpy as np
if __package__:
    from . import contact_turn as ct
else:
    import contact_turn as ct


def project(p,r,q,s,v):
    # Closest point in two intersecting disks: interior, one edge, or corner.
    d = ct.norm(q-p)
    valid = d<=r+s
    a = v-q
    one = q+a*np.minimum(1,s/np.maximum(ct.norm(a),1e-9))[...,None]
    u = ct.unit(q-p)
    along = (r*r-s*s+d*d)/(2*np.maximum(d,1e-9))
    across = np.sqrt(np.maximum(0,r*r-along*along))
    perp = np.stack([-u[...,1],u[...,0]],-1)
    sign = np.where(((v-p)*perp).sum(-1)>=0,1,-1)
    corner = p+along[...,None]*u+(sign*across)[...,None]*perp
    result = np.where((ct.norm(one-p)<=r+1e-7)[...,None],one,corner)
    assert np.all((ct.norm(result-p)<=r+1e-5)|~valid)
    assert np.all((ct.norm(result-q)<=s+1e-5)|~valid)
    return result,valid


def options(b,x,z,t):
    p = x[:,1,None,:2]
    r = x[:,1,2:]-z[:,2:]
    v = z[:,None,:2]
    d = ct.norm(p-b[:,t-2,:2])
    yield z
    for later in range(t,5):
        q = b[None,:,later,:2]
        s = z[:,2:]-b[None,:,later,2]
        proj,ok = project(p,r,q,s,v)
        # The reference already lies in the parent disk.
        for width in (30,65):
            w = np.exp(-.5*(d/width)**2)*ok
            delta = (w[...,None]*(proj-v)).sum(1)/(.75+w.sum(1,keepdims=True))
            for step in (.25,.75,-.25):
                new = z.copy()
                new[:,:2] += step*delta
                shift = new[:,:2]-p[:,0]
                new[:,:2] = p[:,0]+shift/np.maximum(1,ct.norm(shift)/r[:,0])[:,None]
                assert np.all(ct.norm(new[:,:2]-p[:,0])<=r[:,0]+1e-5)
                yield new


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,t,x,s)
        calls = list(options(b,x,z,t))
        rows.append(ct.fresh_local.scores(np.stack(calls,1),y))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ct.ladder.phase.TRAIN])
    forward = [i for i in range(1,dev.shape[1]) if i%3]
    j = forward[dev[:,forward].mean(0).argmax()]
    h = 3+3*dev[:,3::3].mean(0).argmax()
    hand = evaluate(k,t,'gameplay')
    test = np.vstack([evaluate(k,t,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,t,'S30S1'),dev,test])
    print(k,t,j,h,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[ct.ladder.summary(a[:,i]) for i in (0,j,h)],flush=True)


def hindsight(k,t):
    """Diagnostic only, never passed to options or used for selection."""
    from replay import forward_data as fd
    paths,ids,_ = fd.full(k)
    rows = []
    for s in ct.ladder.TEST[:2]:
        _,x,y,z,_ = next(ct.ladder.phase.batches(k,t,s))
        records = paths[[ids.index(name) for name in fd.cases(k,s,t)[3]]]
        np.testing.assert_allclose(records[:,t-3:t-1],x)
        np.testing.assert_allclose(records[:,t-1],y)
        p = x[:,1,:2]
        values = [ct.fresh_local.scores(z[:,None],y)[:,0]]
        for late in range(t,5):
            q = records[:,late]
            xy,ok = project(p,x[:,1,2]-z[:,2],q[:,:2],z[:,2]-q[:,2],z[:,:2])
            call = np.c_[np.where(ok[:,None],xy,z[:,:2]),z[:,2]]
            values.append(ct.fresh_local.scores(call[:,None],y)[:,0])
        rows.append(np.column_stack(values))
    print('hindsight',k,t,[ct.ladder.summary(a) for a in np.vstack(rows).T])


if __name__=='__main__':
    for t in (3,4):
        for k in ('WE','SP'):
            run(k,t)
            hindsight(k,t)
