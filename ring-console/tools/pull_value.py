"""Measure each past pull's incremental value to other historical predictions."""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder,fresh_local,frame_shift
else:
    import profile_ladder as ladder,fresh_local,frame_shift


def iou(distance):
    f = np.clip(distance/2,0,1)
    area = np.arccos(f)-f*np.sqrt(1-f*f)
    return area/(np.pi-area)


def influence(bank,t,width,queries=None):
    # Rows: historical queries. Columns: examples removed in addition to self.
    q = bank[:,t-2,:2]
    radius = bank[:,t-1,2:]
    move = (bank[:,t-1,:2]-q)/(bank[:,t-2,2:]-radius)
    w = np.exp(-.5*(norm(q[:,None]-q)/width)**2)
    w[w<.005] = 0
    np.fill_diagonal(w,0)
    mass = w.sum(1,keepdims=True)+.15
    total = w@move
    def value(pred,i):
        step = pred/np.maximum(norm(pred)[:,None],1.)
        return iou(norm(step-move[i])*(bank[i,t-2,2]-radius[i,0])/radius[i,0])
    reference = value(total/mass,np.arange(len(q)))
    i,j = np.nonzero(w)
    deleted = (total[i]-w[i,j,None]*move[j])/(mass[i]-w[i,j,None])
    gain = reference[i]-value(deleted,i)
    if queries is not None:
        direction = unit(q[i]-q[j])
        delta = np.stack([np.bincount(j,weights=gain*h,minlength=len(q)) for h in direction.T],1)
        slopes = delta/(.5+w.sum(0)[:,None])
        return np.clip((unit(queries[:,None]-q)*slopes).sum(2),-.5,.5)
    delta = np.bincount(j,weights=gain,minlength=len(q))
    return np.clip(delta/(.5+w.sum(0)),-.5,.5)


def predict(bank,x,ref,t,directional=False):
    p = x[:,1,:2]
    q = bank[:,t-2,:2]
    a = unit(bank[:,t-1,:2]-q)
    v = ref[:,:2]-p
    results = [ref]
    for width in (25,55):
        utility = influence(bank,t,width,p if directional else None)
        w = np.exp(-.5*(norm(p[:,None]-q)/width)**2)
        def mean(w):
            return w@a/(.25+w.sum(1,keepdims=True))
        for u in (np.minimum(utility,0),utility,-utility):
            revised = mean(w*np.exp(6*u))
            step = unit(unit(v)+.4*(revised-mean(w)))*norm(v)[:,None]
            results.append(np.c_[p+step,ref[:,2]])
    calls = np.stack(results,1)
    assert np.all(norm(calls[:,:,:2]-p[:,None])+calls[:,:,2]<=x[:,1,2:]+1e-5)
    return calls


def evaluate(k,t,s,directional=False):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,t,s):
        if s=="gameplay":
            hand,_ = fresh_local.collect(k,t)
            x,y = hand[:,:2],hand[:,2]
            ref = frame_shift.forecast(k,t,x,s)
        else:
            ref = list(ladder.phase.options(b,x,z,t))[ladder.INDEX[k,t]]
        rows.append(fresh_local.scores(predict(b,x,ref,t,directional),y))
    return np.vstack(rows)


def run(k,t,directional=False):
    dev = np.vstack([evaluate(k,t,s,directional) for s in ladder.phase.TRAIN])
    choices = [1,2,4,5]
    j = choices[np.argmax(dev[:,choices].mean(0))]
    print(k,t,j,"dev",np.round(dev.mean(0)*100,3),flush=True)
    first,second,hand = [evaluate(k,t,s,directional) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1",directional),dev,test])
    for label,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(label,ladder.summary(a[:,0]),ladder.summary(a[:,j]),
              "opposite",round(100*a[:,3 if j<4 else 6].mean(),3),flush=True)


def transfer(k,t,s,width):
    from replay import transfer_field,transfer_check
    b = np.vstack(transfer_field.banks(k,s))
    _,x,y = zip(*transfer_check.inputs(k,t,s))
    x,y = np.array(x),np.array(y)
    q = b[:,t-2,:2]
    move = (b[:,t-1,:2]-q)/(b[:,t-2,2:]-b[:,t-1,2:])
    u = influence(b,t,width)
    p = x[:,1,:2]
    w = np.exp(-.5*(norm(p[:,None]-q)/width)**2)
    w[w<.005] = 0
    mass = .15+w.sum(1,keepdims=True)
    total = w@move
    radius = x[:,1,2:]*np.median(b[:,t-1,2]/b[:,t-2,2])
    def value(pred,i):
        step = pred/np.maximum(norm(pred)[:,None],1.)
        return score(np.c_[p[i]+step*(x[i,1,2:]-radius[i]),radius[i]],y[i])
    base = value(total/mass,np.arange(len(x)))
    i,j = np.nonzero(w)
    deleted = value((total[i]-w[i,j,None]*move[j])/(mass[i]-w[i,j,None]),i)
    gain = base[i]-deleted
    # Compare removing every negative example to the unchanged history.
    revised = w.copy()
    revised[:,u<0] = 0
    changed = value(revised@move/(.15+revised.sum(1,keepdims=True)),np.arange(len(x)))
    return np.c_[base,changed],np.c_[u[j],gain,w[i,j]]


def audit(k,t):
    for width in (25,55):
        scores,edges = map(np.vstack,zip(*[transfer(k,t,s,width) for s in ladder.TEST[:2]]))
        u,g,w = edges.T
        print(k,t,width,"before/after",np.round(scores.mean(0)*100,3),
              "harmful fraction",*[round(float((g[m]<0).mean()),3)
              for m in ((u<0)&(w>.25),(u>=0)&(w>.25))],
              "gain",*[round(float(g[m].mean()*100),3)
              for m in ((u<0)&(w>.25),(u>=0)&(w>.25))])

if __name__=="__main__":
    for key in ladder.INDEX:
        run(*key)
        audit(*key)
        if key[1]==3:
            print("directional")
            run(*key,directional=True)
