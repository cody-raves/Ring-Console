"""Learn paired R3 overlap gains using out-of-fold historical forecasts."""
import numpy as np
from replay.recent_heading import norm,unit,score
from replay.grid_learning_curve import estimate
if __package__:
    from . import diverse_pool as dp, outward_probe as op
else:
    import diverse_pool as dp, outward_probe as op


def features(b,x,z):
    calls,d = dp.options(b,x,z)
    p = x[:,1,:2]
    move = (calls[:,:,:2]-p[:,None])/(x[:,1,None,2:]-calls[:,:,2:])
    incoming = p-x[:,0,:2]
    tight = x[:,0,2]-x[:,1,2]-norm(incoming)<=2
    radial = unit(p-677.5)
    q = b[:,1,:2]
    past = (b[:,2,:2]-q)/(b[:,1,2:]-b[:,2,2:])
    distance = norm(p[:,None]-q)
    diff = norm(move[:,:,None]-past)
    sep = norm(move-move[:,:1])
    columns = [norm(move),sep,sep**2,sep*tight[:,None]]
    for axis in (unit(incoming),radial,unit(x[:,0,:2]-677.5)):
        proj = (move*axis[:,None]).sum(2)
        columns.extend([proj,abs(proj),proj*tight[:,None]])
    for width in (25,65):
        w = np.exp(-.5*(distance/width)**2)
        support = (w[:,None]*np.exp(-.5*(diff/.4)**2)).sum(2)
        columns.extend([np.log1p(support),support/(.5+w.sum(1,keepdims=True)),
                        sep/(1+w.sum(1,keepdims=True))])
    delta = np.stack(columns,2)
    delta = delta[:,1:]-delta[:,:1]
    valid = d[:,1:]<120
    donor = np.minimum(d[:,1:]/100,1.2)
    return calls,valid,np.concatenate([delta,donor[:,:,None],np.ones_like(donor[:,:,None])],2)


def fit(k,b,extract=features):
    rows = []
    contrasts = []
    for fold in range(5):
        held = np.arange(len(b))%5==fold
        bank,x,y = b[~held],b[held,:2],b[held,2]
        raw = estimate(k,3,bank,x)
        z = op.extend(bank,x,op.adjust(k,bank,x,raw))
        calls,valid,f = extract(bank,x,z)
        values = dp.pool.fresh_local.scores(calls,y)
        data = np.concatenate([f,(values[:,1:]-values[:,:1])[:,:,None]],2)
        rows.append(data[valid])
        i,j = np.triu_indices(4,1)
        contrasts.append((data[:,i]-data[:,j])[valid[:,i]&valid[:,j]])
    a = np.vstack(rows)
    def ridge(a):
        data,target = a[:,:-1],a[:,-1]
        return np.linalg.solve(data.T@data+2*np.eye(data.shape[1]),data.T@target)
    return ridge(a),ridge(np.vstack(contrasts))


def predict(k,b,x,z,extract=features):
    calls,valid,f = extract(b,x,z)
    switch,rank = fit(k,b,extract)
    gain = np.where(valid,f@switch,-np.inf)
    yield z
    for coef in (switch,rank):
        order = np.where(valid,f@coef,-np.inf)
        best = calls[np.arange(len(x)),1+order.argmax(1)]
        for threshold in (0,.05):
            mask = gain.max(1)>threshold
            for strength in (.35,1.):
                yield np.where(mask[:,None],z+strength*(best-z),z)
    # Diagnostic only: force the highest ranked alternative.
    for coef in (switch,rank):
        order = np.where(valid,f@coef,-np.inf)
        yield calls[np.arange(len(x)),1+order.argmax(1)]


def evaluate(k,s,extract=features):
    rows = []
    for b,x,y,z,_ in dp.pool.bg.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = dp.pool.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = dp.pool.frame_shift.forecast(k,3,x,s)
        rows.append(np.column_stack([score(c,y) for c in predict(k,b,x,z,extract)]))
    return np.vstack(rows)


def run(k,extract=features):
    ladder = dp.pool.bg.ladder
    dev = np.vstack([evaluate(k,s,extract) for s in ladder.phase.TRAIN])
    j = 1+dev[:,1:5].mean(0).argmax()
    hand = evaluate(k,'gameplay',extract)
    test = np.vstack([evaluate(k,s,extract) for s in ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1',extract),dev,test])
    print(k,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        old,new = a[:,0],a[:,j]
        for candidate in a[:,-2:].T:
            print('forced: better/rescued',sum(candidate>old),sum((old<.3)&(candidate>=.3)))
        print(label,ladder.summary(old),ladder.summary(new),
              'better/worse',sum(new>old),sum(new<old),
              'rescued/spoiled',sum((old<.3)&(new>=.3)),sum((old>=.8)&(new<.8)),
              (100*a.mean(0)).round(3),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
