"""Transfer geometric rules, not absolute bearings. Private one-step replay."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def geometry(x):
    a,p = x[:,0,:2],x[:,1,:2]
    ray = a-677.5
    u = unit(ray)
    offset = p-677.5
    proj = (offset*u).sum(1)
    disc = proj**2 - norm(offset)**2 + x[:,1,2]**2
    half = np.sqrt(np.maximum(0,disc))
    hit = np.where(proj>=half,proj-half,proj+half)
    edge = abs(x[:,0,2]-norm(ray))
    dist = np.where((disc>=0)&(hit>=0),np.minimum(hit,edge),edge)
    v1 = u*dist[:,None]
    v2 = p-a
    # Interpret the resultant as a heading from the parent, not an endpoint.
    axes = unit(np.stack([v1,v2,v2+v1,v2-v1],1))
    axes = np.concatenate([axes,-axes],1)
    turn = np.stack([(unit(v2)*u).sum(1),u[:,0]*unit(v2)[:,1]-u[:,1]*unit(v2)[:,0]],1)
    features = np.c_[turn,dist/x[:,0,2],norm(v2)/np.maximum(1,x[:,0,2]-x[:,1,2])*3]
    return axes,features


def forecast(bank,x,z,t):
    old = bank[:,t-3:t-1]
    axes,f = geometry(old)
    choices,g = geometry(x)
    p = x[:,1,:2]
    step = bank[:,t-1,:2]-old[:,1,:2]
    v = z[:,:2]-p
    travel = norm(v)[:,None]
    valid = norm(choices)>.9
    calls = np.where(valid[:,:,None],choices,unit(v)[:,None])
    utility = (axes*unit(step)[:,None]).sum(2)
    # Favor rules with small directional error; no use of query outcome.
    reward = np.exp(2*(utility-1))*(norm(axes)>.9)*(norm(step)>3)[:,None]
    space = norm(p[:,None]-old[:,1,:2])/55
    shape = norm(g[:,None]-f)/.75
    out = [z]

    def add(d):
        d = np.where((norm(d)>1e-7)[:,None],unit(d),unit(v))
        out.append(np.c_[p+travel*d,z[:,2]])

    for cost in (shape**2,space**2,space**2+shape**2):
        w = np.exp(-.5*(cost-cost.min(1,keepdims=True)))
        w /= w.sum(1,keepdims=True)
        votes = w@reward
        best = calls[np.arange(len(p)),np.where(valid,votes,-1).argmax(1)]
        add(best)
        absolute = w@unit(step)
        add(absolute)
        # Compare rule and absolute directions as equal-strength corrections.
        add(unit(v)+.25*best)
        add(unit(v)+.25*unit(absolute))
    for d in calls.transpose(1,0,2):
        add(d)
    results = np.stack(out,1)
    np.testing.assert_allclose(norm(results[:,:,:2]-p[:,None]),np.broadcast_to(travel,results.shape[:2]),atol=1e-5)
    return results


def evaluate(k,t,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = list(ladder.phase.options(bank,x,z,t))[ladder.INDEX[k,t]]
        calls = forecast(bank,x,ref,t)
        scores = np.column_stack([score(c,y) for c in calls.transpose(1,0,2)])
        rows.append(np.c_[scores[:,:13],scores[:,13:].max(1)])
    return np.vstack(rows)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    rule = 1+4*int(dev[:,1:13:4].mean(0).argmax())
    blend = 3+4*int(dev[:,3:13:4].mean(0).argmax())
    print(k,t,rule,blend,flush=True)
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for name,a in (("mixed",mixed),("S31",test),("hand",hand)):
        print(name,*[ladder.summary(a[:,j]) for j in (0,rule,rule+1,blend,blend+1,-1)],flush=True)


def resolution(k,s):
    """Check if extra axes help more than simple uniform angular coverage."""
    rows = []
    theta = np.arange(16)*np.pi/8
    grid = np.stack([np.cos(theta),np.sin(theta)],1)
    for bank,x,y,z,_ in ladder.phase.batches(k,3,s):
        a,_ = geometry(x)
        p = x[:,1,:2]
        v = z[:,:2]-p
        values = [score(z,y)]
        expanded = np.concatenate([a,np.stack([-a[:,:,1],a[:,:,0]],2)],1)
        for axes in (expanded,np.broadcast_to(grid,expanded.shape)):
            axes = np.where((norm(axes)>.9)[:,:,None],axes,unit(v)[:,None])
            nearest = axes[np.arange(len(p)),(axes*unit(v)[:,None]).sum(2).argmax(1)]
            for w in (.25,1):
                candidate = p+norm(v)[:,None]*unit((1-w)*unit(v)+w*nearest)
                values.append(score(np.c_[candidate,z[:,2]],y))
            # Diagnostic only: this choice knows the outcome.
            values.append(np.max([score(np.c_[p+norm(v)[:,None]*d,z[:,2]],y)
                                  for d in axes.transpose(1,0,2)],0))
        rows.append(np.column_stack(values))
    return np.vstack(rows)


if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
    for k in ladder.phase.MAPS:
        test = np.vstack([resolution(k,s) for s in ladder.TEST[:2]])
        mixed = np.vstack([test]+[resolution(k,s) for s in ("S30S1",*ladder.phase.TRAIN)])
        for sample in (mixed,test,resolution(k,"gameplay")):
            print(k,"resolution",*[ladder.summary(v) for v in sample.T])
