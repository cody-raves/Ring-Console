"""Does a prior counterpull predict the next one beyond location and heading?"""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import fresh_local as f, prefix_vote
else:
    import fresh_local as f, prefix_vote


def history(k,t,s):
    if s != 'gameplay':
        return prefix_vote.prefixes(k,t,s)
    x = f.collect(k,t)[0][:,:2]
    if t == 3:
        return x
    earlier = f.collect(k,t-1)[0]
    match = norm(x[:,None,:,:2]-earlier[None,:,1:,:2]).max(2)<=2
    assert (match.sum(1)==1).all()
    return np.concatenate([earlier[match.argmax(1),:1],x],axis=1)


def features(a):
    v = np.diff(a[:,:,:2],axis=1,prepend=677.5)
    return a[:,-1,:2],unit(v[:,-1]),(v[:,-1]*v[:,-2]).sum(1)<0


def probe(bank,a,z,t):
    p,h,r = features(a)
    q,g,u = features(bank[:,:t-1])
    move = unit(bank[:,t-1,:2]-q)
    flip = (move*g).sum(1)<0
    w = np.exp(-.5*((norm(p[:,None]-q)/85)**2+(norm(h[:,None]-g)/.9)**2))
    same = w*(r[:,None]==u)
    base = (w@flip+2*flip.mean())/(w.sum(1)+2)
    conditional = (same@flip+3*base)/(same.sum(1)+3)
    v = z[:,:2]-p
    local = (w@move)/(w.sum(1,keepdims=True)+2)
    adjusted = (same@move+3*local)/(same.sum(1,keepdims=True)+3)
    out = [z]
    room = a[:,-1,2:]-z[:,2:]
    for shift in (-.2*r[:,None]*h, -2*(conditional-base)[:,None]*h, adjusted-local):
        step = v/room+shift
        out.append(np.c_[p+room*step/np.maximum(1,norm(step)[:,None]),z[:,2]])
    return out,r,h,base,conditional


def evaluate(k,t,s):
    prefix = history(k,t,s)
    rows = []
    for b,x,y,ref,_ in f.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = f.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = f.frame_shift.forecast(k,t,x,s)
        else:
            z = list(f.ladder.phase.options(b,x,ref,t))[f.ladder.INDEX[k,t]]
        a = prefix[len(rows):len(rows)+len(y)]
        np.testing.assert_allclose(a[:,-2:],x)
        calls,r,h,base,conditional = probe(b,a,z,t)
        flip = ((y[:,:2]-x[:,1,:2])*h).sum(1)<0
        # Diagnostic only: how much would knowing the true sign buy?
        # Never enter the candidate selection with the oracle.
        projection = ((z[:,:2]-x[:,1,:2])*h).sum(1)
        reflected = z.copy()
        reflected[:,:2] -= 2*projection[:,None]*h
        for sign in (conditional>.5,flip):
            calls.append(np.where(((projection<0)!=sign)[:,None],reflected,z))
        for c in calls:
            assert np.all(norm(c[:,:2]-x[:,1,:2])+c[:,2]<=x[:,1,2]+1e-5)
        rows.extend(np.column_stack([r,flip,(base-flip)**2,(conditional-flip)**2,
                                     *[score(c,y) for c in calls]]))
    assert len(rows)==len(prefix)
    return np.vstack(rows)


def run(k,t):
    hand = evaluate(k,t,'gameplay')
    dev = np.vstack([evaluate(k,t,s) for s in f.ladder.phase.TRAIN])
    i = 5+dev[:,5:-1].mean(0).argmax()
    recent = np.vstack([evaluate(k,t,s) for s in f.ladder.TEST[:2]])
    mixed = np.vstack([recent,dev,evaluate(k,t,'S30S1')])
    for flag in (1,0):
        sample = mixed[mixed[:,0]==flag,1]
        print(k,t,flag,int(sample.sum()),len(sample))
    for name,a in [('dev',dev),('hand',hand),('S31',recent),('mixed',mixed)]:
        print(k,t,name,i-4,a[:,2:4].mean(0).round(5),
              (100*a[:,4:].mean(0)).round(3),
              [f.ladder.summary(v) for v in a[:,[4,i]].T],flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        for target in (3,4,5):
            run(key,target)
