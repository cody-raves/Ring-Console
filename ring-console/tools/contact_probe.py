"""Guide contact/travel test. Fit travel only on eligible prior rings."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def gap(x):
    return x[:,0,2]-x[:,1,2]-norm(x[:,1,:2]-x[:,0,:2])


def options(b,x,z,t):
    p = x[:,1,:2]
    direction = unit(z[:,:2]-p)
    room = x[:,1,2]-z[:,2]
    old = norm(z[:,:2]-p)/room
    a = b[:,t-3:t]
    hist = np.clip(norm(a[:,2,:2]-a[:,1,:2])/(a[:,1,2]-a[:,2,2]),0,1)
    g = gap(a)
    length = old.copy()
    for train,test in ((abs(g)<=2,abs(gap(x))<=2),(g>3,gap(x)>3)):
        if train.sum()>=5:
            length[test] = np.median(hist[train])
    yield z
    # Relative to the forecast direction, are neighbors pulling the same way?
    d = norm(p[:,None]-a[:,1,:2])
    w = np.exp(-.5*(d/50)**2)
    votes = w@unit(a[:,2,:2]-a[:,1,:2])/(.5+w.sum(1,keepdims=True))
    agree = (votes*direction).sum(1)
    narrow = (gap(x)>3)&(gap(x)<=15)
    for weight in (1.,.25,agree>.65,agree<.25,narrow,narrow*.25):
        v = (old+weight*(length-old))*room
        yield np.c_[p+v[:,None]*direction,z[:,2]]


def audit(b,x,y,z,t):
    p = x[:,1,:2]
    room = x[:,1,2]-z[:,2]
    direction = unit(z[:,:2]-p)
    truth = y[:,:2]-p
    calls = list(options(b,x,z,t))
    # Hindsight controls, never passed into options.
    for distance in (norm(truth),(direction*truth).sum(1)):
        calls.append(np.c_[p+direction*np.clip(distance,0,room)[:,None],z[:,2]])
    for c in calls:
        assert np.all(norm(c[:,:2]-p)<=room+1e-6)
        np.testing.assert_array_equal(c[:,2],z[:,2])
    return np.column_stack([score(c,y) for c in calls])


def replay(k,t,s):
    rows = []
    for b,x,y,ref,_ in ladder.phase.batches(k,t,s):
        z = next(c for i,c in enumerate(ladder.phase.options(b,x,ref,t))
                 if i==ladder.INDEX[k,t])
        rows.append(audit(b,x,y,z,t))
    return np.vstack(rows)


def evaluate(k,t):
    dev = np.vstack([replay(k,t,s) for s in ladder.phase.TRAIN])
    choice = int(dev[:,:5].mean(0).argmax())
    first,second,hand = [replay(k,t,s) for s in ladder.TEST]
    archive = np.vstack([replay(k,t,"S30S1"),dev,first,second])
    print(k,t,choice,flush=True)
    for name,a in (("archive",archive),("S31",np.vstack([first,second])),
                   ("latest",second),("hand",hand)):
        print(name,(100*a.mean(0)).round(3),(a[:,[0,1,choice,5,6]]>=.8).sum(0),
              (a[:,[0,1,choice,5,6]]<.3).sum(0),"narrow changed",sum(abs(a[:,0]-a[:,5])>1e-9),flush=True)


def route(b,x,z):
    p = x[:,1,:2]
    room = x[:,1,2]-z[:,2]
    axis = x[:,0,:2]-677.5
    q = b[:,1,:2]
    travel = (b[:,2,:2]-q)/(b[:,1,2:]-b[:,2,2:])
    offset = norm(p[:,None]-q)
    gapdiff = np.abs(gap(x)[:,None]-gap(b))
    align = unit(p-x[:,0,:2])@unit(q-b[:,0,:2]).T
    w = np.exp(-.5*(offset/55)**2)*(.5+.5*np.exp(-gapdiff/10+align-1))
    w /= .0001+w.sum(1,keepdims=True)
    truth = p[:,None]+room[:,None,None]*travel
    calls = [z]
    for v in (z[:,:2]-p,axis,-axis,p-x[:,0,:2],p-677.5):
        d = unit(v)
        for f in (.5,.95):
            calls.append(np.c_[p+(room*f)[:,None]*d,z[:,2]])
    def estimate(c):
        half = np.clip(norm(c[:,None,:2]-truth)/(2*c[:,None,2]),0,1)
        area = np.arccos(half)-half*np.sqrt(1-half**2)
        return (w*area/(np.pi-area)).sum(1)
    value = np.column_stack([estimate(c) for c in calls])
    best = value.argmax(1)
    alt = np.stack(calls,axis=1)[np.arange(len(p)),best]
    return calls,[np.where((value.max(1)-value[:,0]>margin)[:,None],alt,z)
                  for margin in (0.,.05,.10)]


def direction_budget(k):
    # Hindsight only: estimate recoverable overlap if we could route between
    # the research ray, both origin signs, incoming and map radial directions.
    rows = []
    for s in ("S30S1",*ladder.phase.TRAIN,*ladder.TEST[:2]):
        for b,x,y,z,_ in ladder.phase.batches(k,3,s):
            calls,selected = route(b,x,z)
            routed = [score(c,y) for c in [z,*selected]]
            routed.append(np.max([score(c,y) for c in calls],axis=0))
            # Same forecast budget, even spacing instead of guide bearings.
            p = x[:,1,:2]
            room = x[:,1,2]-z[:,2]
            h = unit(z[:,:2]-p)
            side = np.c_[-h[:,1],h[:,0]]
            uniform = [score(z,y)]
            for angle in np.arange(5)*2*np.pi/5:
                ray = np.cos(angle)*h+np.sin(angle)*side
                for f in (.5,.95):
                    uniform.append(score(np.c_[p+ray*(room*f)[:,None],z[:,2]],y))
            routed.append(np.max(uniform,axis=0))
            axis = x[:,0,:2]-677.5
            values = []
            for v in (z[:,:2]-p,axis,-axis,p-x[:,0,:2],p-677.5):
                d = unit(v)
                distance = np.clip(((y[:,:2]-p)*d).sum(1),0,room)
                values.append(score(np.c_[p+distance[:,None]*d,z[:,2]],y))
            rows.append(np.column_stack(values+routed))
    for a in (np.vstack(rows),np.vstack(rows[-2:])):
        print(k,len(a),[ladder.summary(a[:,:j].max(1)) for j in (1,3,4,5)])
        print("reference, three routes, guide/uniform hindsight",[ladder.summary(c) for c in a[:,5:].T])


if __name__=="__main__":
    for k in ("WE","SP"):
        direction_budget(k)
    for t in (3,4,5):
        for k in ("WE","SP"):
            evaluate(k,t)
