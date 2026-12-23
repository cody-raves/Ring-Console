"""Same R3 input; compare coverage and selection with diverse local moves."""
import numpy as np
from replay.recent_heading import norm,score
if __package__:
    from . import r3_pool as pool
else:
    import r3_pool as pool


def options(b,x,z):
    p = x[:,1,:2]
    r = x[:,1,2:]-z[:,2:]
    d = norm(p[:,None]-b[:,1,:2])
    move = (b[:,2,:2]-b[:,1,:2])/(b[:,1,2:]-b[:,2,2:])
    move /= np.maximum(1,norm(move)[:,None])
    choices = [(z[:,:2]-p)/r]
    distances = [np.zeros(len(x))]
    for _ in range(4):
        sep = norm(choices[-1][:,None]-move)
        d = np.where(sep<.45,np.inf,d)
        idx = d.argmin(1)
        distances.append(d.min(1))
        choices.append(np.where((d.min(1)<120)[:,None],move[idx],choices[0]))
    calls = np.repeat(z[:,None],5,axis=1)
    calls[:,:, :2] = p[:,None]+r[:,None]*np.stack(choices,1)
    assert np.all(norm(calls[:,:,:2]-p[:,None])<=r+1e-5)
    return calls,np.column_stack(distances)


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in pool.bg.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = pool.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = pool.frame_shift.forecast(k,3,x,s)
        calls,distances = options(b,x,z)
        opts = [*calls.transpose(1,0,2),*pool.choose(b,x,calls)]
        values = np.column_stack([score(v,y) for v in opts])
        coverage = [np.where(distances<=cut,values[:,:5],0).max(1) for cut in (40,80)]
        rows.append(np.column_stack([values,*coverage]))
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in pool.bg.ladder.phase.TRAIN])
    j = 5+dev[:,5:9].mean(0).argmax()
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in pool.bg.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    print(k,j)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[pool.bg.ladder.summary(v) for v in
              (a[:,0],a[:,j],a[:,:2].max(1),a[:,:5].max(1))],
              'changed scores',sum(abs(a[:,j]-a[:,0])>1e-6),
              '40,80',*[pool.bg.ladder.summary(v) for v in a[:,9:].T],flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
