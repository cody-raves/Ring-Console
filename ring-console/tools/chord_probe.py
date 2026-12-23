"""Does an origin-ray intersection improve side choice given the centers?"""
import numpy as np
from scipy.special import expit
from scipy.linalg import solve
from replay.recent_heading import norm,unit,score
if __package__:
    from . import origin_probe as origin
    from . import central_band
else:
    import origin_probe as origin
    import central_band


def side(u):
    return np.c_[-u[:,1],u[:,0]]


def features(x):
    axis,length,_,meta = origin.geometry(x)
    a = x[:,0,:2]-677.5
    p = x[:,1,:2]-677.5
    radial = unit(p)
    transverse = side(radial)
    # Y is positive down on the panel. Positive transverse means clockwise.
    along = origin.dot(a,radial)/200
    across = origin.dot(a,transverse)/200
    position = p/400
    base = np.c_[position,radial,along,across,norm(a)/200,norm(p)/400]
    hit = meta[:,5]
    offset = origin.dot(axis,transverse)
    half = np.sqrt(np.maximum(0,1-(norm(p)*offset/x[:,1,2])**2))*hit
    extra = np.c_[hit,half,length/200,hit*offset,half*offset,offset*length/200]
    return base,extra


def probability(train,x):
    a,b = features(train[:,:2])
    c,d = features(x)
    p = train[:,1,:2]
    u = side(unit(p-677.5))
    sign = np.sign(origin.dot(train[:,2,:2]-p,u))
    def kernel(v,w):
        return np.exp(-.5*norm(v[:,None]-w)**2)
    for old,new in ((a,c),(np.c_[a,b],np.c_[c,d])):
        gram = kernel(old,old)
        coef = np.zeros(len(a))
        for _ in range(30):
            pred = gram@coef
            prob = expit(-pred*sign)
            w = prob*(1-prob)*sign**2
            rhs = w*pred+sign*prob
            coef = solve(w[:,None]*gram+.5*np.eye(len(a)),rhs)
            if np.max(abs(.5*coef-sign*expit(-sign*(gram@coef))))<1e-8:
                break
        else:
            raise RuntimeError("Logistic fit failed to converge")
        yield expit(kernel(new,old)@coef)


def replay(k,s):
    rows = []
    for b,x,y,z,_ in origin.ladder.phase.batches(k,3,s):
        p = x[:,1,:2]
        u = side(unit(p-677.5))
        move = z[:,:2]-p
        before,after = probability(b,x)
        calls = [z]
        for signal in (before-.5,after-.5,after-before):
            v = move+u*(signal*norm(move))[:,None]
            calls.append(np.c_[p+unit(v)*norm(move)[:,None],z[:,2]])
        for call in calls:
            np.testing.assert_allclose(norm(call[:,:2]-p),norm(move),atol=1e-6)
        label = origin.dot(y[:,:2]-p,u)>0
        rows.append(np.column_stack([label,before,after,origin.geometry(x)[3][:,5],
                                     *[score(c,y) for c in calls]]))
    return np.vstack(rows)


def corrected(b,x,z):
    base,_ = probability(b,x)
    p = x[:,1,:2]
    old = z[:,:2]-p
    v = old+side(unit(p-677.5))*((base-.5)*norm(old))[:,None]
    candidate = np.c_[p+unit(v)*norm(old)[:,None],z[:,2]]
    return np.where(origin.geometry(x)[3][:,5:6]>0,z,candidate)


def variants(k,bank,x,z):
    c = corrected(bank,x,z)
    hit = origin.geometry(x)[3][:,5]
    stable = np.ones(len(x),bool)
    for j in (0,1):
        for move in ((2,0),(-2,0),(0,2),(0,-2)):
            shifted = x.copy()
            shifted[:,j,:2] += move
            stable &= origin.geometry(shifted)[3][:,5]==hit
    safe = np.where(stable[:,None],c,z)
    core = central_band.core(bank,x,z) if k=="SP" else z
    both = np.where((norm(core[:,:2]-z[:,:2])>1e-8)[:,None],core,safe)
    return c,safe,core,both


def stress(k,s):
    rows = []
    for bank,x,y,z,_ in origin.ladder.phase.batches(k,3,s):
        c,safe,core,both = variants(k,bank,x,z)
        rows.append(np.column_stack([score(v,y) for v in (z,c,safe,np.rint(z),np.rint(c),np.rint(safe),
                                                          core,both,np.rint(core),np.rint(both))]))
    return np.vstack(rows)


def report(name,a):
    p = a[:,1:3]
    label = a[:,:1]
    print(name,len(a),"correct",((p>.5)==label).sum(0),"Brier",
          ((p-label)**2).mean(0).round(4),
          [origin.ladder.summary(c) for c in a[:,4:].T],flush=True)


if __name__=="__main__":
    for k in ("SP","WE"):
        ladder = origin.ladder
        checks = [stress(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2])]
        for a in (np.vstack(checks),np.vstack(checks[-2:])):
            print(k,"stress",[ladder.summary(c) for c in a.T])
            print("overlap",sum((abs(a[:,2]-a[:,0])>1e-8)&(abs(a[:,6]-a[:,0])>1e-8)))
        groups = [replay(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        archive = np.vstack(groups[:-1])
        report(k,archive)
        report("hit",archive[archive[:,3]>0])
        report("miss",archive[archive[:,3]==0])
        report("S31",np.vstack(groups[-3:-1]))
        report("latest",groups[-2])
        report("hand",groups[-1])
        for name,a in (("mixed",archive),("S31",np.vstack(groups[-3:-1])),
                       ("first",groups[-3]),("latest",groups[-2]),("hand",groups[-1])):
            changed = np.where(a[:,3]==0,a[:,5],a[:,4])
            diff = changed-a[:,4]
            print(name,"miss only",ladder.summary(changed),sum(diff>0),sum(diff<0),
                  "net minus best",round(float(diff.sum()-diff.max()),4))
