"""R3 side length under local disagreement. Private replay only."""
import numpy as np
if __package__:
    from . import axis_quantile as aq
else:
    import axis_quantile as aq


def candidates(b,x,z):
    p,u,r,f,side = aq.project(x,z)
    w = np.c_[-u[:,1],u[:,0]]
    val = (side*w).sum(1)
    q = b[:,1,:2]
    past = (b[:,2,:2]-q)/(b[:,1,2:]-b[:,2,2:])
    signed = (w@past.T)*np.sign(val[:,None])
    d = aq.norm(p[:,None]-q)
    yield z
    for width in (35,75):
        weight = np.exp(-.5*(d/width)**2)
        opposite = (weight*np.maximum(-signed,0)).sum(1)
        support = (weight*np.maximum(signed,0)).sum(1)
        risk = opposite/(.5+opposite+support)
        majority = np.maximum(opposite-support,0)/(.5+opposite+support)
        for factor in (.5*risk,risk,.5*majority,majority):
            new = z.copy()
            new[:,:2] -= side*(r*factor)[:,None]
            assert np.all(aq.norm(new[:,:2]-p)<=r+1e-5)
            yield new


def diagnostics(x,z,y):
    # Reveal-only ceilings for these substitutions, never used in selection.
    p,u,r,_,_ = aq.project(x,z)
    w = np.c_[-u[:,1],u[:,0]]
    val = ((z[:,:2]-p)*w).sum(1)
    true = ((y[:,:2]-p)*w).sum(1)
    sign = np.where(val*true<0,-1,1)
    d = y[:,:2]-z[:,:2]
    along = u*(d*u).sum(1)[:,None]
    for delta in (along,d-along,w*((sign-1)*val)[:,None],w*(sign*true-val)[:,None]):
        v = z[:,:2]+delta-p
        yield np.c_[p+v/np.maximum(1,aq.norm(v)/r)[:,None],z[:,2]]


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in aq.ct.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = aq.ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = aq.ct.frame_shift.forecast(k,3,x,s)
        calls = [*candidates(b,x,z),*diagnostics(x,z,y)]
        rows.append(np.column_stack([aq.score(c,y) for c in calls]))
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in aq.ct.ladder.phase.TRAIN])
    def select(indices):
        return indices[dev[:,indices].mean(0).argmax()]
    j = select([1,2,5,6])
    h = select([3,4,7,8])
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in aq.ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    print(k,j,h,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[aq.ct.ladder.summary(a[:,i]) for i in (0,j,h)],
              np.round(100*a.mean(0),3),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
