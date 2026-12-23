"""Detect local forks using only past targets and observed centers."""
import numpy as np
if __package__:
    from . import contact_turn as ct
else:
    import contact_turn as ct


def options(b,x,z):
    q = b[:,1,:2]
    move = b[:,2,:2]-q
    near = ct.norm(b[:,None,:2,:2]-b[None,:,:2,:2]).max(2)
    far = ct.norm(move[:,None]-move)
    p = x[:,1,:2]
    yield z
    for width in (20,40):
        i,j = np.where(np.triu((near<=width)&(far>100),1))
        if not len(i):
            yield z
            yield z
            continue
        centers = (b[i,:2,:2]+b[j,:2,:2])/2
        d = ct.norm(x[:,None,:,:2]-centers).max(2)
        best = d.argmin(1)
        v = z[:,:2]-p
        axis = ct.unit((move[i]-move[j])[best])
        average = ((move[i]+move[j])/2)[best]
        delta = ((average-v)*axis).sum(1)
        weight = np.exp(-.5*(d.min(1)/50)**2)
        for strength in (.3,.7):
            new = v+axis*(delta*strength*weight)[:,None]
            room = x[:,1,2]-z[:,2]
            yield np.c_[p+new/np.maximum(1,ct.norm(new)/room)[:,None],z[:,2]]


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,3,x,s)
        rows.append(ct.fresh_local.scores(np.stack(list(options(b,x,z)),1),y))
    return np.vstack(rows)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:].mean(0).argmax()
    hand = evaluate(k,'gameplay')
    test = np.vstack([evaluate(k,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,'S30S1'),dev,test])
    print(k,j,flush=True)
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print(label,*[ct.ladder.summary(a[:,i]) for i in (0,j)],
              np.round(100*a.mean(0),4),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
