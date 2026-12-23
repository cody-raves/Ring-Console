"""Origin-first R3 replay using the two observed circles only. Private harness."""
import numpy as np
from scipy.linalg import solve
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def dot(a,b):
    return (a*b).sum(1)


def geometry(x):
    a,b = x[:,0],x[:,1]
    start = a[:,:2]-677.5
    p = b[:,:2]-677.5
    pull = p-start
    axis = unit(start)
    axis[norm(start)<1e-8] = 0
    # First positive intersection along origin -> C1, else closest-edge length.
    projection = dot(axis,p)
    disc = b[:,2]**2-norm(p)**2+projection**2
    root = np.sqrt(np.maximum(disc,0))
    near = np.where(projection>=root,projection-root,projection+root)
    edge = abs(a[:,2]-norm(start))
    hit = (disc>=0)&(near>=0)&(norm(start)>1e-8)
    length = np.where(hit,np.minimum(near,edge),edge)
    gap = a[:,2]-b[:,2]-norm(pull)
    return axis,length,gap,np.c_[start/150,pull/150,length/125,hit,gap/25]


def predict(bank,x):
    a,b,c = bank[:,:3].transpose(1,0,2)
    axis,length,gap,features = geometry(x)
    old,_,_,history = geometry(bank[:,:2])
    target = (c[:,:2]-b[:,:2])/(b[:,2:]-c[:,2:])
    radius = x[:,1,2:]*np.median(c[:,2]/b[:,2])
    room = x[:,1,2:]-radius
    p = x[:,1,:2]

    def call(v):
        z = np.c_[p+room*v/np.maximum(1,norm(v)[:,None]),radius]
        assert np.all(norm(z[:,:2]-p)<=room[:,0]+1e-6)
        return z

    raw = axis*length[:,None]/room
    yield call(raw)
    yield call(-raw)
    # Same spatial kernel with / without origin and intersection information.
    def kernel(q,u,h,v):
        base = np.exp(-.5*(norm(q[:,None]-h)/45)**2)
        extra = np.exp(-.5*norm(u[:,None]-v)**2)
        return base,base*(1+extra)+.15*extra

    spatial,aug = kernel(b[:,:2],history,b[:,:2],history)
    test,augtest = kernel(p,features,b[:,:2],history)
    def fit(mat,query,y):
        return query@solve(mat+.25*np.eye(len(mat)),y,assume_a="pos")

    # Learn which sign to choose using historical R3 projections.
    sign = fit(aug,augtest,np.sign(dot(old,target)))
    yield call(np.where(sign[:,None]>=0,raw,-raw))
    yield call(axis*fit(aug,augtest,dot(old,target))[:,None])
    yield call(fit(spatial,test,target))
    yield call(fit(aug,augtest,target))


def evaluate(k,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,3,s):
        calls = list(predict(bank,x))
        # Test only the incremental effect of adding origin geometry.
        p = x[:,1,:2]
        v = z[:,:2]-p+.5*(calls[-1][:,:2]-calls[-2][:,:2])
        v /= np.maximum(1,norm(v)[:,None]/(x[:,1,2:]-z[:,2:]))
        calls.extend([z,np.c_[p+v,z[:,2]]])
        rows.append(np.column_stack([score(c,y) for c in calls]))
    return np.vstack(rows)


def bearings(k):
    from replay import forward_data
    a,_,splits = forward_data.full(k)
    axis,length,_,_ = geometry(a[:,:2])
    p,q = a[:,0,:2],a[:,1,:2]
    v = axis*length[:,None]
    results = []
    for start,direction in ((q,axis),(q,-axis),(q,q-p),(q,q-677.5),
                            (p,q-p+v),(p,q-p-v),(p,q-p)):
        ray = unit(direction)
        delta = a[:,4,:2]-start
        distance = norm(delta-ray*np.maximum(0,dot(ray,delta))[:,None])
        results.append(distance<=a[:,4,2])
    rows = np.column_stack(results)
    for m in (np.ones(len(a),bool),np.char.startswith(splits,"S31")):
        print(k,m.sum(),"R5 ray hits",rows[m].sum(0),"either resultant",rows[m,4:6].any(1).sum())


if __name__=="__main__":
    for k in ("WE","SP"):
        bearings(k)
        groups = [evaluate(k,s) for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST)]
        for name,a in (("archive",np.vstack(groups[:-1])),("S31",np.vstack(groups[-3:-1])),
                       ("latest",groups[-2]),("hand",groups[-1])):
            print(k,name,[ladder.summary(c) for c in a.T],flush=True)
