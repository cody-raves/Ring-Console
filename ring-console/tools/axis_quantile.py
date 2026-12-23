"""Conditional longitudinal R3 travel; private replay harness."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import contact_turn as ct
else:
    import contact_turn as ct


def project(x,z):
    p = x[:,1,:2]
    incoming = p-x[:,0,:2]
    axis = unit(incoming)
    reach = x[:,1,2]-z[:,2]
    move = (z[:,:2]-p)/reach[:,None]
    forward = (move*axis).sum(1)
    side = move-forward[:,None]*axis
    return p,axis,reach,forward,side


def calls(b,x,z):
    p,u,r,f,side = project(x,z)
    q = b[:,1,:2]
    past = (b[:,2,:2]-q)/(b[:,1,2:]-b[:,2,2:])
    proj = u@past.T
    cross = np.c_[-u[:,1],u[:,0]]
    residual = cross@past.T-(cross*side).sum(1)[:,None]
    limit = np.sqrt(np.maximum(0,1-norm(side)**2))
    order = proj.argsort(1)
    for width in (40,90):
        distance = norm(p[:,None]-q)/width
        for sigma in (.3,1.):
            w = np.exp(-.5*(distance**2+(residual/sigma)**2))
            cdf = np.take_along_axis(w,order,axis=1).cumsum(1)
            j = (cdf>=.5*cdf[:,-1:]).argmax(1)
            median = proj[np.arange(len(x)),order[np.arange(len(x)),j]]
            target = np.clip(median,-limit,limit)
            factor = w.sum(1)/(w.sum(1)+3)
            for mode in ('all','conflict'):
                change = factor*(target-f)*(norm(u)>.99)
                if mode=='conflict':
                    change *= target*f<0
                yield np.c_[z[:,:2]+u*(r*change)[:,None],z[:,2]]


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,3,x,s)
        predictions = [z,*calls(b,x,z)]
        values = []
        for c in predictions:
            p,u,r,f,_ = project(x,c)
            assert np.all(norm(c[:,:2]-p)<=r+1e-5)
            values.append(np.c_[score(c,y),f])
        truth = project(x,y)[3]
        rows.append(np.stack([*values,np.c_[norm(y[:,:2]-p),truth]],1))
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:-1,0].mean(0).argmax()
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    print(k,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        reversal = a[:,-1,1]<0
        print(label,'reversals',sum(reversal),'actual rows, predicted columns: forward, reverse',
              np.bincount(2*reversal+(a[:,0,1]<0),minlength=4).reshape(2,2))
        for i in (0,j):
            v,f = a[:,i].T
            wrong = (f<0)!=reversal
            print(i,ct.ladder.summary(v),'wrong sign',sum(wrong),'severe wrong',sum(wrong&(v<.3)),
                  'large wrong',sum(wrong&(abs(a[:,-1,1])>.5)),
                  'new errors',sum(wrong&((a[:,0,1]<0)==reversal)),
                  'subgroup means',[round(float(100*v[m].mean()),2) if m.any() else None
                                    for m in (wrong,~wrong,reversal,~reversal)],flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
