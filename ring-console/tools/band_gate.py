"""Predict mid-band membership and lateral correction from prior replay errors."""
import numpy as np
from pathlib import Path
import json
from replay import transfer_field
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder, outward_probe as op, hit_bounds
else:
    import profile_ladder as ladder, outward_probe as op, hit_bounds


def features(b,x,z):
    p = x[:,1,:2]
    q = b[:,1,:2]
    v = z[:,:2]-p
    forward = unit(v)
    side = np.c_[-forward[:,1],forward[:,0]]
    def project(a,d):
        return (a*d).sum(1)
    incoming = p-x[:,0,:2]
    history = unit(b[:,2,:2]-q)
    distance = norm(p[:,None]-q)
    even = [norm(v)/(x[:,1,2]-z[:,2]),norm(incoming)/(x[:,0,2]-x[:,1,2]),
            norm(p-677.5)/400,np.minimum(distance.min(1)/60,2)]
    odd = []
    for direction in (unit(incoming),unit(p-677.5)):
        even.append(project(direction,forward))
        odd.append(project(direction,side))
    for width in (30.,80.):
        w = np.exp(-.5*(distance/width)**2)
        w /= .25+w.sum(1,keepdims=True)
        mean = w@history
        density = (w[...,None]*(q-p[:,None])/width).sum(1)
        even.extend([project(mean,forward),norm(mean),project(density,forward)])
        odd.extend([project(mean,side),project(density,side)])
    return np.column_stack(even),np.column_stack(odd),side


def batch(b,x,y,z):
    even,odd,side = features(b,x,z)
    p = x[:,1,:2]
    lateral = (unit(y[:,:2]-p)*side).sum(1)
    return np.c_[z,p,y,score(z,y),lateral,side,even,odd]


def collect(k,s):
    return np.vstack([batch(b,x,y,z) for b,x,y,z,_ in ladder.phase.batches(k,3,s)])


def shadow_we3(train,b,x,z):
    even,odd,side = features(b,x,z)
    _,_,gated = predict("WE",train,np.c_[z,x[:,1,:2],side,even,odd])
    shadow = hit_bounds.shadow_we3(b,x,z)
    # Prioritize the frozen shadow when both rules propose changing the call.
    changed = norm(shadow[:,:2]-z[:,:2])>1e-6
    return shadow,np.where(changed[:,None],shadow,gated)


def combined(k,train,b,x,y,z):
    assert k=="WE"
    shadow,both = shadow_we3(train,b,x,z)
    return np.c_[score(z,y),score(shadow,y),score(both,y)]


def predict(k,train,visible):
    # Layout of visible: ref circle, R2 center, perpendicular, even and odd features.
    lo = .6 if k=="WE" else .3
    hi = .8 if k=="WE" else .6
    mid = (train[:,8]>=lo)&(train[:,8]<hi)
    def design(a):
        even,odd = a[:,-18:-6],a[:,-6:]
        return np.c_[even,abs(odd)],odd
    e,o = design(train)
    u,v = design(visible)
    def ridge(a,b,target):
        return b@np.linalg.solve(a.T@a+8*np.eye(a.shape[1]),a.T@target)
    likelihood = mid.mean()+ridge(e-e.mean(0),u-e.mean(0),mid-mid.mean())
    turn = ridge(o[mid],v,train[mid,9])
    turn = np.clip(turn,-.2,.2)
    z,p,side = visible[:,:3],visible[:,3:5],visible[:,5:7]
    move = z[:,:2]-p
    def rotate(t):
        return np.c_[p+np.cos(t[:,None])*move+np.sin(t[:,None])*norm(move)[:,None]*side,z[:,2]]
    flag = likelihood>=mid.mean()
    return flag,rotate(turn),rotate(np.where(flag,turn,0.))


def evaluate(k,train,test):
    visible = np.c_[test[:,:5],test[:,10:]]
    flag,allrows,gated = predict(k,train,visible)
    y = test[:,5:8]
    return np.c_[test[:,8],score(allrows,y),score(gated,y),flag]


def fresh(k):
    records = [json.loads(p.read_text(encoding="utf-8-sig"))
               for p in Path("replay/manual_calls").glob("*-r3.json")]
    rows = [r for r in records if r["map"]==k and r["status"]=="scored"]
    x,y,z = [np.array([r[key] for r in rows]) for key in ("inputs","actual","outward_crop")]
    return batch(np.vstack(transfer_field.banks(k,"gameplay")),x,y,z)


def crossfit(k,bank):
    from replay import grid_learning_curve as grid
    rows = []
    for fold in range(5):
        hold = np.arange(len(bank))%5==fold
        b,x,y = bank[~hold],bank[hold,:2],bank[hold,2]
        z = grid.estimate(k,3,b,x)
        ref = op.extend(b,x,op.adjust(k,b,x,z))
        rows.append(batch(b,x,y,ref))
    return np.vstack(rows)


def older(k,combo=False):
    rows = []
    for s in ("S30S1",*ladder.phase.TRAIN):
        for b,x,y,z,_ in ladder.phase.batches(k,3,s):
            train = crossfit(k,b)
            rows.append(combined(k,train,b,x,y,z) if combo else evaluate(k,train,batch(b,x,y,z)))
    return np.vstack(rows)


def compare_shadow():
    k = "WE"
    train = np.vstack([collect(k,s) for s in ladder.phase.TRAIN])
    groups = [np.vstack([combined(k,train,b,x,y,z) for b,x,y,z,_ in ladder.phase.batches(k,3,s)])
              for s in ladder.TEST]
    for a in (np.vstack(groups[:2]),*groups,np.vstack([older(k,True),*groups[:2]])):
        print([ladder.summary(c) for c in a.T])


def report(k,name,a):
    before,_,after,flag = a.T
    mid = (before>=.6)&(before<.8) if k=="WE" else (before>=.3)&(before<.6)
    print(k,name,[ladder.summary(c) for c in a[:,:3].T],"flag/mid/allmid",
          int(flag.sum()),sum(mid&(flag>0)),sum(mid),
          "gained/lost",sum((before<.8)&(after>=.8)),sum((before>=.8)&(after<.8)),flush=True)


if __name__=="__main__":
    compare_shadow()
    for k in ("WE","SP"):
        old = np.vstack([collect(k,s) for s in ladder.phase.TRAIN])
        first,second,hand = [evaluate(k,old,collect(k,s)) for s in ladder.TEST]
        report(k,"S31",np.vstack([first,second]))
        report(k,"split1",first)
        report(k,"split2",second)
        report(k,"hand",hand)
        report(k,"fresh",evaluate(k,old,fresh(k)))
        report(k,"archive",np.vstack([older(k),first,second]))
