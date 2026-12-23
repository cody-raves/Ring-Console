"""One-step lateral room expansion. Requires private replay."""
import numpy as np
from replay import transfer_field
if __package__:
    from . import axis_quantile as aq, sector_vote
else:
    import axis_quantile as aq, sector_vote


def expand(b,x,z,t):
    p,u,r,f,side = aq.project(x,z)
    used = aq.norm(side)
    slack = np.maximum(0,np.sqrt(np.maximum(0,1-f*f))-used)
    gap = x[:,0,2]-x[:,1,2]-aq.norm(p-x[:,0,:2])
    past = b[:,t-3:t]
    q = past[:,1,:2]
    w = np.c_[-u[:,1],u[:,0]]
    orientation = np.sign((w*side).sum(1))
    moves = (past[:,2,:2]-q)/(past[:,1,2:]-past[:,2,2:])
    lateral = (w@moves.T)*orientation[:,None]
    weight = np.exp(-.5*(aq.norm(p[:,None]-q)/45)**2)
    support = (weight*lateral).sum(1)/(.25+(weight*abs(lateral)).sum(1))
    yield z
    for gate in (np.ones(len(x)),gap<=2,(gap<=2)*np.maximum(0,support)):
        for scale in (.15,.4):
            new = z.copy()
            delta = gate*scale*np.minimum(slack,used)
            new[:,:2] += aq.unit(side)*(r*delta)[:,None]
            assert np.all(aq.norm(new[:,:2]-p)<=r+1e-5)
            assert np.allclose(((new[:,:2]-p)*u).sum(1),r*f,atol=1e-5)
            yield new


def compare(b,x,z):
    shadow = sector_vote.predict(b,x,z,4)[:,3]
    alt = list(expand(b,x,z,4))[1]
    combo = list(expand(b,x,shadow,4))[1]
    return np.stack([z,alt,shadow,combo],1)


def shadow_sp4(pairs):
    """Measured R2/R3 only; reference, expansion, sector, combined."""
    x = np.asarray(pairs,float)
    z = sector_vote.shadow_sp4(x)[:,0]
    bank = np.vstack(transfer_field.banks('SP','gameplay'))
    return compare(bank,x,z)


def stress():
    ct = aq.ct
    rng = np.random.default_rng(431)
    batches = []
    for s in ct.ladder.TEST[:2]:
        b,x,y,_,_ = next(ct.ladder.phase.batches('SP',4,s))
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        ref = ct.frame_shift.forecast('SP',4,pairs,s)
        a = ct.fresh_local.scores(compare(b,pairs,ref),np.tile(y,(9,1)))
        print(s,[ct.ladder.summary(v) for v in a[:len(x)].T])
        batches.append(a.reshape(9,len(x),4))
    a = np.concatenate(batches,axis=1)
    d = (a[:,:,1:]-a[:,:,:1])*100
    boot = rng.choice(d[0],size=(5000,a.shape[1]),axis=0).mean(1)
    print('CI',np.percentile(boot,[2.5,97.5],axis=0),'noise wins',
          (d[1:].mean(1)>0).sum(0),'noise gain',d[1:].mean((0,1)))


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in aq.ct.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = aq.ct.fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = aq.ct.frame_shift.forecast(k,t,x,s)
        else:
            z = list(aq.ct.ladder.phase.options(b,x,z,t))[aq.ct.ladder.INDEX[k,t]]
        scores = aq.ct.fresh_local.scores(np.stack(list(expand(b,x,z,t)),1),y)
        p,u,r,f,side = aq.project(x,z)
        tight = x[:,0,2]-x[:,1,2]-aq.norm(p-x[:,0,:2])<=2
        actual = ((y[:,:2]-p)*aq.unit(side)).sum(1)/r
        row = np.c_[scores,tight,aq.norm(side),actual]
        if (k,t)==('SP',4):
            row = np.c_[row,aq.ct.fresh_local.scores(compare(b,x,z),y)[:,2:]]
        rows.append(row)
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in aq.ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:7].mean(0).argmax()
    hand = evaluate(k,t,'gameplay')
    test = np.vstack([evaluate(k,t,s) for s in aq.ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,t,'S30S1'),dev,test])
    print(k,t,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        if (k,t)==('SP',4):
            print(label,'sector, combined',*[aq.ct.ladder.summary(v) for v in a[:,-2:].T])
        print(label,*[aq.ct.ladder.summary(a[:,i]) for i in (0,j)],
              np.round(100*a[:,:7].mean(0),3),flush=True)
    for tight in (1,0):
        a = mixed[mixed[:,7]==tight]
        if len(a):
            print(tight,len(a),np.round([a[:,8].mean(),abs(a[:,9]).mean(),
                  a[:,9].mean(),(a[:,9]>a[:,8]).mean()],3))


if __name__=='__main__':
    for key in aq.ct.ladder.INDEX:
        run(*key)
    stress()
