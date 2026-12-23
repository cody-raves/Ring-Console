"""Sensitivity to reveal-center displacement only. Never changes official hits."""
import numpy as np
from replay.recent_heading import norm, score
if __package__:
    from . import long_arc, terrain_match, profile_ladder as ladder
else:
    import long_arc, terrain_match, profile_ladder as ladder


def bounds(c,y,eps):
    v = y[:,:2]-c[:,:2]
    d = norm(v)[:,None]
    u = v/np.maximum(1e-10,d)
    u[d[:,0]<1e-10] = [1.,0.]
    low = score(c,np.c_[c[:,:2]+(d+eps)*u,y[:,2]])
    high = score(c,np.c_[c[:,:2]+np.maximum(0.,d-eps)*u,y[:,2]])
    actual = score(c,y)
    assert np.all(low<=actual+1e-8) and np.all(high>=actual-1e-8)
    return np.column_stack([low,actual,high])


def agreement(x,ref,arc,terrain):
    p = x[:,1,:2]
    v = ref[:,:2]-p
    def side(c):
        w = c[:,:2]-p
        return v[:,0]*w[:,1]-v[:,1]*w[:,0]
    agree = (side(arc)*side(terrain)>0)&long_arc.eligible(x,ref)
    small = norm(arc[:,:2]-ref[:,:2])<norm(terrain[:,:2]-ref[:,:2])
    selected = np.where(small[:,None],arc,terrain)
    return np.where(agree[:,None],selected,ref)


def shadow_we3(bank,x,ref):
    """Frozen challenger for a measured pair; no reveal required."""
    arc = list(long_arc.proposals(bank,x,ref))[3]
    terrain = list(terrain_match.calls("WE",bank,x,ref))[4]
    return agreement(x,ref,arc,terrain)


def evaluate(k,t,s):
    out=[]
    for b,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = next(c for i,c in enumerate(ladder.phase.options(b,x,z,t)) if i==ladder.INDEX[k,t])
        calls = [ref]
        if t==3:
            calls.extend([list(long_arc.proposals(b,x,z))[3 if k=="WE" else 2],
                          list(terrain_match.calls(k,b,x,z))[4]])
            if k=="WE":
                calls.append(agreement(x,*calls))
        eps = np.sqrt(2)*1355/2048 if s!="gameplay" else 1.
        out.append(np.stack([bounds(c,y,eps) for c in calls],axis=1))
    return np.vstack(out)


def report(label,a):
    hits = a>=.8
    if a.shape[1]==4:
        delta = a[:,3,1]-a[:,0,1]
        ci = np.percentile(np.random.default_rng(404).choice(delta,(5000,len(a))).mean(1)*100,[2.5,97.5])
        print("paired interval pp",ci.round(3))
        print("agree",sum(abs(delta)>1e-8),[ladder.summary(a[:,i,1]) for i in (0,3)])
    print(label,len(a),hits.sum(0).tolist(),end=" ")
    for h in hits.transpose(1,0,2)[1:]:
        lost = hits[:,0,1]&~h[:,1]
        gained = ~hits[:,0,1]&h[:,1]
        print("loss/robust, gain/robust",lost.sum(),sum(hits[:,0,0]&~h[:,2]),
              gained.sum(),sum(~hits[:,0,2]&h[:,0]),end=" ")
    print(flush=True)


if __name__=="__main__":
    for k,t in ladder.INDEX:
        groups = [evaluate(k,t,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        for name,a in (("archive",np.vstack(groups[:-1])),("S31",np.vstack(groups[4:6])),
                       ("hand",groups[-1])):
            report(k+str(t)+" "+name,a)
        if (k,t)==("WE",3):
            report("WE3 PL",groups[2])
            report("WE3 S31S1",groups[4])
            report("WE3 S31S2",groups[5])
