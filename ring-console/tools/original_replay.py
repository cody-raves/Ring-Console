"""World's Edge R1+R2 only. Requires private replay environment."""
import numpy as np
from replay import forward_data
from replay.recent_heading import norm, unit, score
from ring_console import worlds_edge, vision
if __package__:
    from . import fresh_local as f, original_geometry as geometry, original_constraints as rules
else:
    import fresh_local as f, original_geometry as geometry, original_constraints as rules


def default(x):
    result = []
    for pair in x:
        c,_ = worlds_edge.predict([vision.RingCircle(i,*v) for i,v in enumerate(pair,1)])
        result.append([c.x,c.y,c.radius])
    return np.array(result)


def calls(x,bank,ref):
    p = x[:,1,:2]
    points = geometry.candidates(x)
    assert points.shape==(len(x),4,2)
    yield 'default',default(x),None
    yield 'research',ref,None
    # Endpoint -> R3 is our adapter, NOT an instruction from the guide.
    # Keep the guide's 400:650 ratio and project to the nearest legal center.
    radius = x[:,1,2]*400/650
    room = x[:,1,2]-radius
    for name,history in [('guide',None),('guide+history',bank)]:
        idx = rules.choose(x,points,history)
        end = points[np.arange(len(x)),idx]
        delta = end-p
        z = np.c_[p+unit(delta)*np.minimum(norm(delta),room)[:,None],radius]
        assert np.all(norm(z[:,:2]-p)+radius<=x[:,1,2]+1e-6)
        yield name,z,end


def evaluate(s):
    paths,_,splits = forward_data.full('WE')
    archive = paths[np.asarray(splits)==s]
    data = []
    for bank,x,y,ref,_ in f.ladder.phase.batches('WE',3,s):
        if s=='gameplay':
            triples,_ = f.collect('WE',3)
            x,y = triples[:,:2],triples[:,2]
            ref = f.frame_shift.forecast('WE',3,x,s)
        else:
            rows = archive[len(data):len(data)+len(x)]
            np.testing.assert_allclose(rows[:,:2],x)
            np.testing.assert_allclose(rows[:,2],y)
            assert not (norm(x[:,None,:,:2]-bank[None,:,:2,:2]).max(2)<1e-6).any()
        p = x[:,1,:2]
        incoming = p-x[:,0,:2]
        truth = y[:,:2]-p
        def reverse(v):
            return (v*incoming).sum(1)<0
        cols = [reverse(truth)]
        for name,z,end in calls(x,bank,ref):
            assert np.isfinite(z).all()
            v = z[:,:2]-p
            aligned = (unit(v)*unit(truth)).sum(1)>=np.sqrt(.5)
            cols.extend([score(z,y),aligned,reverse(v),norm(v)<1e-6])
            if end is not None and s!='gameplay':
                cols.append(norm(end-rows[:,4,:2])-rows[:,4,2])
        if s!='gameplay':
            dist = norm(geometry.candidates(x)-rows[:,None,4,:2])
            cols.extend([dist.min(1)<=rows[:,4,2],norm(p-rows[:,4,:2])<=rows[:,4,2]])
        data.extend(np.column_stack(cols))
    if s!='gameplay':
        assert len(data)==len(archive)
    return np.vstack(data)


def report(name,a):
    truth = a[:,0]>0
    print(name,len(a),'reversals',truth.sum())
    i = 1
    for model in ('default','research','guide','guide+history'):
        scores,aligned,pred,zero = a[:,i:i+4].T
        i += 4
        print(model,f.ladder.summary(scores),'within45',int(aligned.sum()),
              'reverse TP/FP',int(pred[truth].sum()),int(pred[~truth].sum()),'zero',int(zero.sum()))
        if model.startswith('guide') and name!='hand':
            miss = a[:,i]
            print('in R5',sum(miss<=0),'median outside px',round(np.median(np.maximum(miss,0)),2))
            i += 1
    if name!='hand':
        print('any of 4, C2 in R5',a[:,i:].sum(0))


def run():
    # Approximate centers from the guide illustration, translated to our origin.
    shift = np.array([169.,170.])
    example = np.array([[[602.,706.,274.],[587.,829.,145.]]])
    example[0,:,:2] += shift
    pts = geometry.candidates(example)[0]-shift
    np.testing.assert_allclose(pts[:2],[[610,878],[564,780]],atol=2)
    np.testing.assert_allclose(pts[::2]+pts[1::2],[[1174,1658]]*2)
    print('illustration',pts.round(1))
    report('hand',evaluate('gameplay'))
    recent = np.vstack([evaluate(s) for s in ('S31S1','S31S2')])
    report('S31',recent)
    mixed = np.vstack([recent,*[evaluate(s) for s in ('S30S1','S30S2','PL','Playoffs')]])
    report('mixed',mixed)


if __name__=='__main__':
    run()
