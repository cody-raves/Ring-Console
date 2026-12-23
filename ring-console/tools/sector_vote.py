"""R3: compare angular coverage of local examples with radial weighting."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import angle_alert as alert,profile_ladder as ladder
else:
    import angle_alert as alert,profile_ladder as ladder


def weights(q,p):
    # Rays from the inserted query; first perpendicular bisector wins.
    # Integral of squared boundary radius approximates sector area.
    theta = np.arange(128)*np.pi/64
    axes = np.stack([np.cos(theta),np.sin(theta)],1)
    for center in p:
        offset = q-center
        d = norm(offset)
        loc,inv = np.unique(offset,axis=0,return_inverse=True)
        inv = inv.ravel()
        distance = norm(loc)
        if distance.min()<1e-6:
            yield np.tile((d<1e-6)/sum(d<1e-6),(2,1))
            continue
        inverse = 2*(loc@axes.T)/distance[:,None]**2
        ids = inverse.argmax(0)
        radius = 1/np.maximum(inverse.max(0),1e-8)
        rows = []
        for exponent in (0,2):
            mass = np.bincount(ids,weights=(radius<=80)*(radius/40)**exponent,minlength=len(loc))
            rows.append(mass[inv]/np.bincount(inv)[inv]/max(mass.sum(),1e-8))
        yield np.stack(rows)


def predict(bank,x,z,t):
    p = x[:,1,:2]
    q = bank[:,t-2,:2]
    a = unit(bank[:,t-1,:2]-q)
    v = z[:,:2]-p
    out = [z]
    angular = np.stack(list(weights(q,p)))
    d = norm(q-p[:,None])
    radial = np.exp(-.5*(d/40)**2)
    radial /= np.maximum(radial.sum(1,keepdims=True),1e-9)
    for w in angular.transpose(1,0,2):
        for change in (w@a,(w-radial)@a):
            for gain in (.25,.75):
                move = unit(unit(v)+gain*change)*norm(v)[:,None]
                out.append(np.c_[p+move,z[:,2]])
    return np.stack(out,1)


def evaluate(k,t,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = list(ladder.phase.options(bank,x,z,t))[ladder.INDEX[k,t]]
        calls = predict(bank,x,ref,t)
        p = x[:,1,:2]
        assert np.all(norm(calls[:,:,:2]-p[:,None])+calls[:,:,2]<=x[:,1,2:]+1e-5)
        rows.append(np.column_stack([score(c,y) for c in calls.transpose(1,0,2)]))
    return np.vstack(rows)


def missed(k):
    dev = np.vstack([alert.evaluate(k,3,s) for s in ladder.phase.TRAIN])
    threshold = np.quantile(dev[:,0],.75)
    rows = []
    for s in ladder.TEST[:2]:
        for bank,x,y,z,_ in ladder.phase.batches(k,3,s):
            risk = alert.predict(k,3,bank,x,z)[0]
            p,q = x[:,1,:2],bank[:,1,:2]
            near = norm(p[:,None]-q)<40
            u = unit(y[:,:2]-p)
            bad = alert.dot(unit(z[:,:2]-p),u)<np.cos(np.pi/6)
            aligned = (u@unit(bank[:,2,:2]-q).T)>np.cos(np.pi/6)
            rows.append(np.c_[near.sum(1),(near&aligned).sum(1)][bad&(risk<threshold)])
    r = np.vstack(rows)
    print(k,"unflagged / no nearby / nearby aligned",len(r),sum(r[:,0]==0),sum(r[:,1]>0))


def shadow_sp4(pairs):
    """Gameplay comparison only: return reference and sector vote for R4."""
    from replay import combined_field,transfer_field
    x = np.asarray(pairs,float)
    if (x.ndim!=3 or x.shape[1:]!=(2,3) or len(x)==0 or not np.isfinite(x).all()
            or np.any(x[:,0,2]<=x[:,1,2]) or np.any(x[:,1,2]<=0)):
        raise ValueError("Expected measured R2 and R3 on 1355 panel")
    bank = np.vstack(transfer_field.banks("SP","gameplay"))
    z = combined_field.predict("SP",4,x,"gameplay")
    return predict(bank,x,z,4)[:,[0,3]]


def stress_sp4():
    if __package__:
        from . import pull_boundary
    else:
        import pull_boundary
    def options(b,x,z,t):
        return predict(b,x,z,t).transpose(1,0,2)
    pull_boundary.stress("SP",4,3,options,evaluate)


def run(k,t):
    dev = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
    choice = 1+int(dev[:,1:].mean(0).argmax())
    print(k,t,choice,(100*dev.mean(0)).round(3),flush=True)
    first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1"),dev,test])
    for label,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(label,ladder.summary(a[:,0]),ladder.summary(a[:,choice]),flush=True)


if __name__=="__main__":
    for k in ladder.phase.MAPS:
        missed(k)
    for key in ladder.INDEX:
        run(*key)
    stress_sp4()
