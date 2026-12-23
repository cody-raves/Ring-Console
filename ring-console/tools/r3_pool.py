"""R3 option overlap and pre-reveal local expected IoU. Private replay."""
import numpy as np
from replay import grid_learning_curve
from replay.recent_heading import norm,score
if __package__:
    from . import band_gate as bg,sp_shadow,fresh_local,frame_shift,transfer_overlap
else:
    import band_gate as bg,sp_shadow,fresh_local,frame_shift,transfer_overlap


def candidates(k,b,x,z,train):
    if k=='WE':
        a,c = bg.shadow_we3(train,b,x,z)
    else:
        _,_,a,c = sp_shadow.chord_probe.variants(k,b,x,z)
    grid = grid_learning_curve.estimate(k,3,b,x)
    transfer = list(transfer_overlap.calls(transfer_overlap.fit(b,3),x,z))[-1]
    return np.stack([z,a,c,grid,transfer],1)


def choose(b,x,calls):
    p = x[:,1,:2]
    d = norm(p[:,None]-b[:,1,:2])
    moves = (b[:,2,:2]-b[:,1,:2])/(b[:,1,2:]-b[:,2,2:])
    radius = calls[:,:,2:]
    room = x[:,1,2,None,None]-radius
    error = norm((calls[:,:,:2]-p[:,None])[:,:,None]-room[:,:,:,None]*moves)
    u = np.clip(error/(2*radius),0,1)
    area = np.arccos(u)-u*np.sqrt(1-u*u)
    overlap = area/(np.pi-area)
    for width in (25,65):
        weights = np.exp(-.5*(d/width)**2)
        value = (overlap*weights[:,None]).sum(2)
        cost = norm(calls[:,:,:2]-calls[:,:1,:2])/radius[:,:,0]
        for penalty in (.1,.5):
            j = (value-penalty*cost).argmax(1)
            yield calls[np.arange(len(x)),j]


def evaluate(k,s,train):
    rows = []
    for b,x,y,z,_ in bg.ladder.phase.batches(k,3,s):
        if s=='gameplay':
            a,_ = fresh_local.collect(k,3)
            x,y = a[:,:2],a[:,2]
            z = frame_shift.forecast(k,3,x,s)
        history = bg.crossfit(k,b) if train is None and k=='WE' else train
        calls = candidates(k,b,x,z,history)
        opts = [*calls.transpose(1,0,2),*choose(b,x,calls)]
        rows.append(np.column_stack([score(v,y) for v in opts]))
    return np.vstack(rows)


def run(k):
    train = np.vstack([bg.collect(k,s) for s in bg.ladder.phase.TRAIN]) if k=='WE' else None
    hand = evaluate(k,'gameplay',train)
    test = np.vstack([evaluate(k,s,train) for s in bg.ladder.TEST[:2]])
    dev = np.vstack([evaluate(k,s,None) for s in bg.ladder.phase.TRAIN])
    j = 5+dev[:,5:].mean(0).argmax()
    print('dev choice',j,flush=True)
    mixed = np.vstack([evaluate(k,'S30S1',None),dev,test])
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        print('choice, narrow',bg.ladder.summary(a[:,j]),bg.ladder.summary(a[:,5]))
        print(k,label,len(a),np.round(a.mean(0)*100,3),flush=True)
        for n in (1,3,5):
            print(n,bg.ladder.summary(a[:,:n].max(1)),flush=True)


if __name__=='__main__':
    for key in ('WE','SP'):
        run(key)
