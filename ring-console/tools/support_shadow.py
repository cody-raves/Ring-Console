"""R3 paired shadow evaluation. Uses prior-only training folds for older rows."""
import numpy as np
if __package__:
    from . import distinct_support as ds,band_gate as bg,chord_probe as cp
else:
    import distinct_support as ds,band_gate as bg,chord_probe as cp


def compare(k,b,x,z,train):
    shadow = bg.shadow_we3(train,b,x,z)[1] if k=='WE' else cp.variants(k,b,x,z)[3]
    calls = [z,shadow]
    for call in ds.bounded(b,x,z):
        m = shadow[:,:2]-x[:,1,:2]+call[:,:2]-z[:,:2]
        room = x[:,1,2]-z[:,2]
        new = x[:,1,:2]+m/np.maximum(1,ds.norm(m)/room)[:,None]
        assert np.all(ds.norm(new-x[:,1,:2])<=room+1e-5)
        calls.append(np.c_[new,z[:,2]])
    return np.stack(calls,1)


def training(k):
    if k=='WE':
        return np.vstack([bg.collect(k,s) for s in bg.ladder.phase.TRAIN])


def blind(k,pairs):
    x = np.asarray(pairs,float)
    if k not in ('WE','SP') or x.ndim!=3 or x.shape[1:]!=(2,3):
        raise ValueError('Expected R1 and R2 only')
    if not np.isfinite(x).all() or not np.all(x[:,0,2]>x[:,1,2]) or not np.all(x[:,1,2]>0):
        raise ValueError('Check measured pair')
    b = np.vstack(bg.transfer_field.banks(k,'gameplay'))
    z = ds.ct.frame_shift.forecast(k,3,x,'gameplay')
    return compare(k,b,x,z,training(k))


def evaluate(k,s,train):
    rows = []
    for b,x,y,z,_ in bg.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = ds.ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = ds.ct.frame_shift.forecast(k,3,x,s)
        if k=='WE' and s not in bg.ladder.TEST:
            train = bg.crossfit(k,b)
        calls = compare(k,b,x,z,train)
        if s=='gameplay':
            np.testing.assert_allclose(calls,blind(k,x))
        rows.append(ds.ct.fresh_local.scores(calls,y))
    return np.vstack(rows)


def run(k):
    train = training(k)
    first,last,hand = [evaluate(k,s,train) for s in bg.ladder.TEST]
    test = np.vstack([first,last])
    mixed = np.vstack([*[evaluate(k,s,None) for s in ('S30S1',*bg.ladder.phase.TRAIN)],test])
    for name,a in [('hand',hand),('latest',last),('S31',test),('mixed',mixed)]:
        print(k,name,[bg.ladder.summary(v) for v in a.T],flush=True)


def stress(k):
    train = training(k)
    rng = np.random.default_rng(431)
    chunks = []
    for s in bg.ladder.TEST[:2]:
        b,x,y,_,_ = next(bg.ladder.phase.batches(k,3,s))
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        ref = ds.ct.frame_shift.forecast(k,3,pairs,s)
        a = ds.ct.fresh_local.scores(compare(k,b,pairs,ref,train),np.tile(y,(9,1)))
        chunks.append(a.reshape(9,len(x),4))
    for a in (chunks[1],np.concatenate(chunks,axis=1)):
        d = (a[:,:,2:]-a[:,:,1:2])*100
        boot = rng.choice(d[0],size=(5000,a.shape[1]),axis=0).mean(1)
        print(k,a.shape[1],np.percentile(boot,[2.5,97.5],axis=0),
              'noise wins',(d[1:].mean(1)>0).sum(0),
              'noise mean',100*a[1:].mean((0,1)),
              'over 80',(a[1:].mean(1)>=.8).sum(0))


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
        stress(key)
