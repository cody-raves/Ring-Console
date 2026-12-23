"""Predict a late center from the visible pair before constraining R3/R4."""
import numpy as np
from replay import forward_data as fd
if __package__:
    from . import lens_projection as lens, chord_probe
else:
    import lens_projection as lens, chord_probe

ct = lens.ct


def region(b,x,t,width):
    p = x[:,1,:2]
    q = b[:,t-2,:2]
    prior = b[:,t-3,:2]
    approach = ct.unit(p-x[:,0,:2])
    length = ct.norm(p-x[:,0,:2])/(x[:,0,2]-x[:,1,2])
    prev = ct.norm(q-prior)/(b[:,t-3,2]-b[:,t-2,2])
    cost = (ct.norm(p[:,None]-q)/width)**2
    cost += (ct.norm(approach[:,None]-ct.unit(q-prior))/1.2)**2
    cost += ((length[:,None]-prev)/.25)**2
    weights = np.exp(-.5*(cost-cost.min(1,keepdims=True)))
    r5 = x[:,1,2]*np.median(b[:,4,2]/b[:,t-2,2])
    room = x[:,1,2]-r5
    moves = (b[:,4,:2]-q)/(b[:,t-2,2:]-b[:,4,2:])
    moves /= np.maximum(1,ct.norm(moves)[:,None])
    # Locate the highest-density neighborhood in normalized R5 travel.
    density = weights@np.exp(-.5*(ct.norm(moves[:,None]-moves)/.4)**2)
    peak = moves[density.argmax(1)]
    local = weights*np.exp(-.5*(ct.norm(peak[:,None]-moves)/.4)**2)
    center = p+room[:,None]*(local@moves/local.sum(1,keepdims=True))
    return center,r5


def forecast(b,x,z,t):
    calls = [z]
    regions = []
    for width in (35,75):
        center,r5 = region(b,x,t,width)
        regions.append(center)
        s = z[:,2]-r5
        r = x[:,1,2]-z[:,2]
        xy,ok = lens.project(x[:,1,:2],r,center,s,z[:,:2])
        assert ok.all()
        for strength in (.35,1.):
            call = np.c_[z[:,:2]+strength*(xy-z[:,:2]),z[:,2]]
            assert np.all(ct.norm(call[:,:2]-x[:,1,:2])<=r+1e-5)
            calls.append(call)
    agree = ct.norm(regions[0]-regions[1])<=30
    for i in (1,2):
        calls.append(np.where(agree[:,None],calls[i],z))
    return np.stack(calls,1),regions


def compare(b,x,z):
    shadow = chord_probe.variants('SP',b,x,z)[3]
    calls,_ = forecast(b,x,shadow,3)
    return calls[:,[0,5,6]]


def stress():
    rng = np.random.default_rng(431)
    chunks = []
    for s in ct.ladder.TEST:
        b,x,y,_,_ = next(ct.ladder.phase.batches('SP',3,s))
        if s=='gameplay':
            a,_ = ct.fresh_local.collect('SP',3)
            x,y = a[:,:2],a[:,2]
        pairs = np.tile(x,(9,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        z = ct.frame_shift.forecast('SP',3,pairs,s)
        results = ct.fresh_local.scores(compare(b,pairs,z),np.tile(y,(9,1)))
        chunks.append(results.reshape(9,len(x),3))
    for a in (chunks[-1],np.concatenate(chunks[:2],axis=1)):
        delta = 100*(a[:,:,1:]-a[:,:,:1])
        print('changed',np.sum(abs(delta[0])>1e-6,axis=0),
              'noisy gains',delta[1:].mean((0,1)),
              'noisy wins',np.sum(delta[1:].mean(1)>0,axis=0))


def evaluate(k,t,s):
    rows = []
    for b,x,y,z,_ in ct.ladder.phase.batches(k,t,s):
        if s=='gameplay':
            a,_ = ct.fresh_local.collect(k,t)
            x,y = a[:,:2],a[:,2]
            z = ct.frame_shift.forecast(k,t,x,s)
        calls,regions = forecast(b,x,z,t)
        scores = ct.fresh_local.scores(calls,y)
        if (k,t)==('SP',3):
            scores = np.column_stack([scores,ct.fresh_local.scores(compare(b,x,z),y)])
        if s in ct.ladder.TEST[:2]:
            paths,ids,_ = fd.full(k)
            records = paths[[ids.index(name) for name in fd.cases(k,s,t)[3]]]
            np.testing.assert_allclose(records[:,t-3:t-1],x)
            np.testing.assert_allclose(records[:,t-1],y)
            late = records[:,4,:2]
            errors = [ct.norm(v-late) for v in [x[:,1,:2],z[:,:2],*regions]]
            scores = np.column_stack([scores,*errors,ct.norm(regions[0]-regions[1])])
        rows.append(scores)
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ct.ladder.phase.TRAIN])
    j = 1+dev[:,1:5].mean(0).argmax()
    hand = evaluate(k,t,'gameplay')
    test = np.vstack([evaluate(k,t,s) for s in ct.ladder.TEST[:2]])
    mixed = np.vstack([evaluate(k,t,'S30S1'),dev,test[:,:-5]])
    print(k,t,j,'R5 median px',np.median(test[:,-5:-1],0).round(1),
          'within 60',np.sum(test[:,-5:-1]<=60,0),flush=True)
    errors = test[:,-5:]
    for group in (errors[:,4]<=30,errors[:,4]>30):
        print('count, median error, within 60',sum(group),
              np.median(errors[group,2]),sum(errors[group,2]<=60))
    for label,a in [('hand',hand),('S31',test),('mixed',mixed)]:
        if (k,t)==('SP',3):
            print('combined',*[ct.ladder.summary(v) for v in a[:,7:10].T])
        print(label,*[ct.ladder.summary(a[:,i]) for i in (0,j,5,6)],flush=True)


if __name__=='__main__':
    for t in (3,4):
        for k in ('WE','SP'):
            run(k,t)
    stress()
