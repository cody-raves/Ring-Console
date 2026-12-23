"""Rank the guide's 11 calls by predicted improvement over the reference."""
import numpy as np
from replay import hybrid
from replay.recent_heading import norm,unit,score
if __package__:
    from . import contact_probe as cp
else:
    import contact_probe as cp


def design(k,b,x,z,turn=False):
    calls = np.stack(cp.route(b,x,z)[0],1)
    p = x[:,1,None,:2]
    if turn:
        calls = calls[:,[0,3,5,7,9]].copy()
        vec = calls[:,1:,:2]-p
        vec = np.where((norm(vec)<1e-8)[...,None],calls[:,:1,:2]-p,vec)
        calls[:,1:,:2] = p+unit(vec)*norm(calls[:,:1,:2]-p)[...,None]
        np.testing.assert_allclose(norm(calls[:,:,:2]-p)-norm(calls[:,:1,:2]-p),0,atol=1e-6)
    move = calls[:,:,:2]-p
    room = x[:,1,None,2]-calls[:,:,2]
    d = unit(move)
    def project(u):
        return (unit(u)*d).sum(2)
    edge = norm(p-677.5)/400
    contact = np.exp(-np.maximum(0,cp.gap(x)[:,None])/5)
    travel = norm(move)/room
    delta = norm(move-move[:,:1])/room
    radial = project(p-677.5)
    incoming = project(p-x[:,0,None,:2])
    origin = project(x[:,0,None,:2]-677.5)
    terms = [travel,travel*contact,travel*edge,radial,radial*edge,incoming,
             incoming*edge,incoming*contact,origin,origin*contact,origin*edge]
    _,_,clearance,validity = hybrid.layers(k)
    for f in (1.,1.5,2.):
        loc = p+f*move
        i,j = np.clip(np.rint(loc),0,1354).astype(int).transpose(2,0,1)
        terms.extend([np.minimum(1,clearance[j,i]/40),np.clip(validity[j,i]/40,-1,1)])
    for ring in (2,4):
        dist = norm(calls[:,:,None,:2]-b[None,None,:,ring,:2])
        for width in (25.,75.):
            weight = np.exp(-.5*(dist/width)**2)
            terms.append(np.log1p(weight.sum(2)))
            if ring==4:
                reach = calls[:,:,2:]-b[None,None,:,4,2]
                terms.append(np.log1p((weight*(dist<=reach)).sum(2)))
    # Every candidate is paired with the same match's reference call.
    diff = np.stack(terms,2)
    return calls,np.dstack([diff-diff[:,:1],delta,delta**2,project(move[:,:1])-1])


def labeled(k,b,x,y,z,turn=False):
    c,f = design(k,b,x,z,turn)
    actual = np.column_stack([score(v,y) for v in c.transpose(1,0,2)])
    return np.dstack([f,actual])


def collect(k,s,turn=False):
    rows = []
    for b,x,y,z,_ in cp.ladder.phase.batches(k,3,s):
        rows.append(labeled(k,b,x,y,z,turn))
    return np.vstack(rows)


def fit(train):
    a = train[:,1:,:-1].reshape(-1,train.shape[2]-1)
    y = (train[:,1:,-1]-train[:,:1,-1]).ravel()
    return np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@y)


def evaluate(data,coef):
    gain = data[:,:,:-1]@coef
    best = gain.argmax(1)
    actual = data[:,:,-1]
    return np.column_stack([actual[:,0]]+[np.where(gain.max(1)>margin,
        actual[np.arange(len(best)),best],actual[:,0]) for margin in (0,.025,.05)])


def extension(data,coef):
    gain = data[:,:,:-1]@coef
    return np.column_stack([data[:,0,-1]]+[np.where((gain.argmax(1)==2)&(gain[:,2]>margin),
        data[:,2,-1],data[:,0,-1]) for margin in (0,.025,.05)])


def older(k):
    from replay import grid_learning_curve as grid
    if __package__:
        from . import outward_probe as op
    else:
        import outward_probe as op
    rows = []
    for s in ("S30S1",*cp.ladder.phase.TRAIN):
        for b,x,y,z,_ in cp.ladder.phase.batches(k,3,s):
            folds = []
            for i in range(5):
                held = np.arange(len(b))%5==i
                h,p = b[~held],b[held,:2]
                base = grid.estimate(k,3,h,p)
                ref = op.extend(h,p,op.adjust(k,h,p,base))
                folds.append(labeled(k,h,p,b[held,2],ref))
            coef = fit(np.vstack(folds))
            rows.append(extension(labeled(k,b,x,y,z),coef))
    return np.vstack(rows)


if __name__=="__main__":
    for k in ("SP","WE"):
        direction = fit(np.vstack([collect(k,s,True) for s in cp.ladder.phase.TRAIN]))
        r,u,h = [evaluate(collect(k,s,True),direction) for s in cp.ladder.TEST]
        for label,a in (("S31",np.vstack([r,u])),("latest",u),("hand",h)):
            print(k,label,"turn only",[cp.ladder.summary(c) for c in a.T])
        train = np.vstack([collect(k,s) for s in cp.ladder.phase.TRAIN])
        coef = fit(train)
        one,two,manual = [extension(collect(k,s),coef) for s in cp.ladder.TEST]
        for label,a in (("S31",np.vstack([one,two])),("hand",manual),
                        ("archive",np.vstack([older(k),one,two]))):
            diff = a-a[:,:1]
            print(k,label,"extend",[cp.ladder.summary(c) for c in a.T],
                  "W/L",(diff>1e-8).sum(0),(diff< -1e-8).sum(0),flush=True)
        first,second,hand = [evaluate(collect(k,s),coef) for s in cp.ladder.TEST]
        for name,a in (("S31",np.vstack([first,second])),("first",first),("latest",second),("hand",hand)):
            print(k,name,[cp.ladder.summary(c) for c in a.T],"changed",np.sum(abs(a-a[:,:1])>1e-8,axis=0))
