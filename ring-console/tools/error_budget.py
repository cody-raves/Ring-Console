"""Retrospective R3 error budget and forecast-only miss triage."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def evaluate(k,s):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,3,s):
        p = x[:,1,:2]
        v = z[:,:2]-p
        d = norm(p[:,None]-b[:,1,:2])
        w = np.exp(-.5*(d/50)**2)
        history = unit(b[:,2,:2]-b[:,1,:2])
        agreement = ((w@history)*unit(v)).sum(1)/(.25+w.sum(1))
        risk = 1-agreement
        truth = unit(y[:,:2]-p)
        turn = np.arccos(np.clip((truth*unit(v)).sum(1),-1,1))
        ideal = np.c_[p+truth*norm(v)[:,None],z[:,2]]
        shorter = [np.c_[p+factor*v,z[:,2]] for factor in (.75,.5)]
        room = x[:,1,2:]-z[:,2:]
        capped = np.c_[p+unit(v)*np.minimum(norm(v)[:,None],.65*room),z[:,2]]
        rows.append(np.c_[score(z,y),score(ideal,y),turn,risk,
                          score(shorter[0],y),score(shorter[1],y),score(capped,y)])
    return np.vstack(rows)


def report(k,a):
    baseline,ideal,turn,risk = a[:,:4].T
    severe = baseline<.3
    top = np.argsort(-risk)[:int(np.ceil(.2*len(a)))]
    print(k,ladder.summary(baseline),"perfect severe",100*np.where(severe,1.,baseline).mean(),
          "correct severe heading",100*np.where(severe,ideal,baseline).mean())
    print("highest risk",len(top),severe[top].sum(),"perfect heading on risk",100*(baseline.mean()+
          (ideal[top]-baseline[top]).sum()/len(a)))
    for mask in (severe,(baseline>=.3)&(baseline<.6),(baseline>=.6)&(baseline<.8),baseline>=.8):
        print(sum(mask),round(100*(ideal[mask]-baseline[mask]).sum()/len(a),3),
              round(np.degrees(np.median(turn[mask])),2) if mask.any() else None)


def shorten(groups):
    dev = np.vstack(groups[1:4])
    threshold = np.quantile(dev[:,3],.8)
    print("frozen threshold",threshold)
    for a in (np.vstack(groups[:-1]),np.vstack(groups[4:6]),*groups[4:]):
        mask = a[:,3]>=threshold
        scores = np.where(mask[:,None],a[:,[0,4,5,6]],a[:,:1])
        print("flagged",sum(mask),"severe",sum(mask&(a[:,0]<.3)),
              [ladder.summary(c) for c in scores.T])


if __name__=="__main__":
    for k in ("WE","SP"):
        groups = [evaluate(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        report(k+" mixed",np.vstack(groups[:-1]))
        report(k+" S31",np.vstack(groups[4:6]))
        shorten(groups)
