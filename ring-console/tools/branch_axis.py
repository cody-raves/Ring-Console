"""Rank conflicting historical steps by position along their difference."""
import numpy as np
if __package__:
    from . import contact_turn as ct, lateral_room
else:
    import contact_turn as ct, lateral_room


def options(b,x,z,t):
    p = x[:,1,:2]
    q = b[:,t-2,:2]
    move = b[:,t-1,:2]-q
    gap = ct.norm(q[:,None]-q)
    divergence = ct.norm(move[:,None]-move)
    i,j = np.where(np.triu((gap<=100)&(divergence>1.4*ct.norm(move).mean()),1))
    yield z
    if not len(i):
        yield from [z]*8
        return
    axis = ct.unit(move[i]-move[j])
    mid = (q[i]+q[j])/2
    offset = p[:,None]-mid
    guide = (offset*axis).sum(2)
    order = ((q[i]-q[j])*axis).sum(1)
    v = z[:,:2]-p
    target = (move[i]+move[j])/2
    bias = (axis*target).sum(1)-v@axis.T
    for width in (25,50):
        w = np.exp(-.5*(ct.norm(offset)**2+gap[i,j]**2/4)/width**2)
        for learned in (False,True):
            choice = guide*np.sign(order) if learned else guide
            # Choose a single branch per pair; downweight ambiguous boundaries.
            delta = bias+.5*divergence[i,j]*np.sign(choice)
            weight = w*np.minimum(abs(choice)/15,1)*np.minimum(abs(order)/15,1)
            shift = ((weight*delta)@axis)/(1+weight.sum(1,keepdims=True))
            for strength in (.25,.75):
                new = v+strength*shift
                room = x[:,1,2]-z[:,2]
                out = np.c_[p+new/np.maximum(1,ct.norm(new)/room)[:,None],z[:,2]]
                assert np.all(ct.norm(out[:,:2]-p)<=room+1e-5)
                yield out


def compare(b,x,z):
    previous = lateral_room.compare(b,x,z)[:,3]
    combined = list(options(b,x,previous,4))[5]
    return np.stack([z,previous,combined],1)


def shadow_sp4(pairs):
    x = np.asarray(pairs,float)
    z = lateral_room.sector_vote.shadow_sp4(x)[:,0]
    b = np.vstack(lateral_room.transfer_field.banks('SP','gameplay'))
    return compare(b,x,z)


def stress():
    rng = np.random.default_rng(431)
    batches = []
    for s in ct.ladder.TEST[:2]:
        b,x,y,_,_ = next(ct.ladder.phase.batches('SP',4,s))
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        ref = ct.frame_shift.forecast('SP',4,pairs,s)
        a = ct.fresh_local.scores(compare(b,pairs,ref),np.tile(y,(9,1)))
        batches.append(a.reshape(9,len(x),3))
    a = np.concatenate(batches,axis=1)
    d = (a[:,:,2:]-a[:,:,:2])*100
    boot = rng.choice(d[0],size=(5000,a.shape[1]),axis=0).mean(1)
    print('CI',np.percentile(boot,[2.5,97.5],axis=0),'noise wins',
          (d[1:].mean(1)>0).sum(0),'noise gain',d[1:].mean((0,1)))


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,t,x,s)
        else:
            z = list(ct.ladder.phase.options(b,x,z,t))[ct.ladder.INDEX[k,t]]
        calls = list(options(b,x,z,t))
        if (k,t)==('SP',4):
            calls.append(compare(b,x,z)[:,2])
        rows.append(ct.fresh_local.scores(np.stack(calls,1),y))
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:9].mean(0).argmax()
    hand = evaluate(k,t,'gameplay')
    test = np.vstack([evaluate(k,t,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,t,'S30S1'),dev,test])
    print(k,t,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        if (k,t)==('SP',4):
            print(label,'combined',ct.ladder.summary(a[:,9]))
        print(label,*[ct.ladder.summary(a[:,i]) for i in (0,j)],
              np.round(100*a.mean(0),3),flush=True)


if __name__=='__main__':
    for key in ct.ladder.INDEX:
        run(*key)
    stress()
