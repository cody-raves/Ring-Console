"""Does a local slope improve a local constant pull? Private replay only."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def estimate(offset, move, width):
    # Weighted affine fit with unpenalized intercept at the query center.
    u = offset/width
    w = np.exp(-.5*norm(u)**2)
    mass = w.sum(1, keepdims=True)
    w = w/np.maximum(mass, 1e-12)
    mean = (w[..., None]*u).sum(1)
    diff = u-mean[:, None]
    left = (w[..., None]*diff).transpose(0,2,1)
    beta = np.linalg.solve(left@diff+.15*np.eye(2), left@move)
    intercept = w@move
    change = -np.einsum("ni,nij->nj", mean, beta)
    effective = 1/np.maximum((w*w).sum(1, keepdims=True), 1e-12)
    support = mass/(mass+1)*np.clip((effective-2)/4,0,1)
    return intercept, change, support


def options(bank, x, ref, t):
    p = x[:, 1, :2]
    rel = bank[:, t-2, :2][None]-p[:, None]
    move = (bank[:, t-1, :2]-bank[:, t-2, :2])/(bank[:, t-2, 2:]-bank[:, t-1, 2:])
    r = ref[:, 2:]
    room = x[:, 1, 2:]-r
    v = (ref[:, :2]-p)/room
    yield ref
    for width in (40.,80.):
        base, delta, support = estimate(rel, move, width)
        for d in (delta, base+delta-v):
            step = v+support*.5*d
            yield np.c_[p+room*step/np.maximum(1,norm(step)[:, None]),r]
            yield np.c_[p+room*norm(v)[:, None]*unit(step),r]


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = next(c for i,c in enumerate(ladder.phase.options(b,x,z,t))
                   if i==ladder.INDEX[k,t])
        dist = norm(x[:, 1, None, :2]-b[None, :, t-2, :2])
        nearby = dist<=40
        count = nearby.sum(1)
        heading = unit(b[:,t-1,:2]-b[:,t-2,:2])
        agreement = norm(nearby@heading)/np.maximum(count,1)
        predictions = list(options(b,x,ref,t))
        for c in predictions:
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-6)
        rows.append(np.column_stack([*[score(c,y) for c in predictions],agreement,count]))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    choice = 1+int(dev[:,1:-2].mean(0).argmax())
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    print(k,t,choice,"dev",(dev[:,[0,choice]].mean(0)*100).round(3),flush=True)
    for name,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(name,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),flush=True)
    if t==3:
        for name,a in (("earlier",mixed[:-len(test)]),("mixed",mixed),("S31",test),
                       ("latest",second),("hand",hand)):
            dense = a[:,-1]>=3
            agree = a[:,-2]>=.8
            print(name,"sparse / split / aligned", *[
                ladder.summary(g[:,0]) if len(g) else []
                for g in (a[~dense],a[dense&~agree],a[dense&agree])])


def stress_sp4():
    from replay import combined_field, transfer_field, marker_check
    rng = np.random.default_rng(8104)
    results = []
    for s in ladder.TEST:
        bank = np.vstack(transfer_field.banks("SP",s))
        _,x,y = marker_check.cases("SP",4,s)
        q = np.tile(x,(17,1,1))
        q[len(x):] += rng.normal(size=q[len(x):].shape)*[2,2,1]
        truth = np.tile(y,(17,1))
        ref = combined_field.predict("SP",4,q,s)
        alt = list(options(bank,q,ref,4))[5]
        a = np.stack([score(z,truth).reshape(17,len(x)) for z in (ref,alt)],axis=-1)
        np.testing.assert_allclose(a[0],evaluate("SP",4,s)[:,[0,5]])
        results.append(a)
    for name,a in zip((*ladder.TEST,"S31"),[*results,np.concatenate(results[:2],axis=1)]):
        old,new = a[1:].transpose(2,0,1)
        d = 100*(new-old).mean(1)
        diff = a[0,:,1]-a[0,:,0]
        ci = np.percentile(rng.choice(diff,(5000,len(diff))).mean(1)*100,[2.5,97.5])
        print(name,"paired interval",ci.round(3),"noise mean",round(d.mean(),3),
              "wins mean / nonloss hits / nonloss severe",sum(d>0),
              sum((new>=.8).sum(1)>=(old>=.8).sum(1)),
              sum((new<.3).sum(1)<=(old<.3).sum(1)))


if __name__=="__main__":
    stress_sp4()
    for key in ladder.INDEX:
        run(*key)
