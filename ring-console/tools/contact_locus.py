"""R3: intersect contact loci and score support from repeated destinations."""
import numpy as np
if __package__:
    from . import contact_turn as ct, diverse_pool
else:
    import contact_turn as ct, diverse_pool


def options(b,x,z):
    yield z
    p = x[:,1,None,:2]
    q = b[:,1,:2]
    dest = b[:,2,:2]
    r = x[:,1,2:]-z[:,2:]
    s = b[:,1,2]-b[:,2,2]
    d = ct.norm(q-p)
    axis = ct.unit(q-p)
    perp = np.stack([-axis[...,1],axis[...,0]],-1)
    along = (r*r-s*s+d*d)/np.maximum(2*d,1e-6)
    across = np.sqrt(np.maximum(0,r*r-along**2))
    base = p+axis*along[...,None]
    sign = np.where(((dest-base)*perp).sum(2)<0,-1,1)
    pole = base+perp*(sign*across)[...,None]
    valid = (d>abs(r-s)+1)&(d<r+s)&(abs(ct.norm(dest-q)-s)<=2)
    valid &= (x[:,0,2:]-x[:,1,2:]-ct.norm(p-x[:,0,None,:2])<=2)
    # Do not project a near-concentric forecast onto the outer rim.
    valid &= ct.norm(z[:,None,:2]-p)>.6*r
    repeats = ct.norm(dest[:,None]-dest)
    count = (repeats<=15).sum(1)-1
    for width in (8,20):
        cost = (ct.norm(pole-dest)/width)**2+(ct.norm(pole-z[:,None,:2])/40)**2
        for minimum in (0,1):
            w = np.exp(-.5*cost)*valid*(count>=minimum)
            correction = (w[...,None]*(pole-z[:,None,:2])).sum(1)/(.75+w.sum(1,keepdims=True))
            for step in (.25,.75):
                out = z.copy()
                out[:,:2] += step*correction
                assert np.all(ct.norm(out[:,:2]-p[:,0])<=r[:,0]+1e-5)
                yield out


def fixed_options(b,x,z):
    p = x[:,1,:2]
    room = x[:,1,2:]-z[:,2:]
    d = ct.norm(p[:,None]-b[:,2,:2])
    valid = d<=room+2
    parent = ct.norm(p[:,None]-b[:,1,:2])
    error = ct.norm(z[:,None,:2]-b[:,2,:2])
    for cost in (parent,error,np.hypot(parent,error)):
        best = np.where(valid,cost,np.inf).argmin(1)
        step = b[best,2,:2]-p
        point = p+step/np.maximum(1,ct.norm(step)[:,None]/room)
        for blend in (.25,1.):
            yield np.where(valid.any(1)[:,None],np.c_[z[:,:2]+blend*(point-z[:,:2]),z[:,2]],z)


def coverage(b,x,z,y):
    # Hindsight diagnostics only. Correct up to 2 px of contact rounding.
    p = x[:,1,:2]
    d = ct.norm(p[:,None]-b[:,2,:2])
    room = x[:,1,2:]-z[:,2:]
    valid = d<=room+2
    dist = ct.norm(y[:,None,:2]-b[:,2,:2])
    best = np.where(valid,dist,np.inf).argmin(1)
    step = b[best,2,:2]-p
    point = p+step/np.maximum(1,ct.norm(step)[:,None]/room)
    fixed = np.where(valid.any(1)[:,None],np.c_[point,z[:,2]],z)
    calls,_ = diverse_pool.options(b,x,z)
    scores = ct.fresh_local.scores(calls,y)
    augmented = np.maximum(scores.max(1),ct.fresh_local.scores(fixed[:,None],y)[:,0])
    return np.c_[scores[:,0],scores.max(1),augmented,((dist<=15)&valid).any(1)]


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,3,x,s)
        scores = ct.fresh_local.scores(np.stack(list(options(b,x,z)),1),y)
        fixed = ct.fresh_local.scores(np.stack(list(fixed_options(b,x,z)),1),y)
        rows.append(np.c_[scores,coverage(b,x,z,y),fixed])
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in ct.ladder.phase.TRAIN])
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    choices = [0]
    for group in ([1,2,5,6],[3,4,7,8]):
        choices.append(group[dev[:,group].mean(0).argmax()])
    choices.append(13+dev[:,13:].mean(0).argmax())
    print(k,choices,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[ct.ladder.summary(a[:,i]) for i in choices],
              'hindsight',*[ct.ladder.summary(a[:,i]) for i in (10,11)],
              'near on severe',a[a[:,0]<.3,12].sum(),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
