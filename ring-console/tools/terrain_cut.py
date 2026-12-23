"""Test terrain cuts between historical parent centers, not forecast endpoints."""
import numpy as np
from replay import hybrid
from replay.recent_heading import norm,unit,score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def cuts(mask,p,q):
    # Penalize only intervening terrain, not starts inside marked terrain.
    count = np.zeros((len(p),len(q)))
    for t in np.linspace(0,1,17):
        pos = (1-t)*p[:,None]+t*q
        i,j = np.clip(np.rint(pos),0,1354).astype(int).transpose(2,0,1)
        hit = mask[j,i]
        if t==0:
            clear = ~hit
        elif t==1:
            clear &= ~hit
        else:
            count += hit
    return np.where(clear,1-np.exp(-count/2),0)


def predict(mask,bank,x,z,t):
    p = x[:,1,:2]
    q = bank[:,t-2,:2]
    blocked = cuts(mask,p,q)
    d = norm(p[:,None]-q)
    a = unit(bank[:,t-1,:2]-q)
    incoming = unit(p-x[:,0,:2])@unit(q-bank[:,t-3,:2]).T
    v = z[:,:2]-p
    out = [z]
    def vote(w):
        return (w@a)/(.25+w.sum(1,keepdims=True))
    for width in (35,70):
        w = np.exp(-.5*(d/width)**2)
        base = vote(w)
        for match in (False,True):
            selected = w*np.exp(2*(incoming-1)) if match else w
            same = vote(selected)
            screened = vote(selected*(1-blocked))
            for change in (same-base,screened-base,screened-same):
                step = unit(unit(v)+.4*change)*norm(v)[:,None]
                out.append(np.c_[p+step,z[:,2]])
    calls = np.stack(out,1)
    assert np.all(norm(calls[:,:,:2]-p[:,None])+calls[:,:,2]<=x[:,1,2:]+1e-5)
    return calls


def path_options(mask,bank,x,z,t):
    p = x[:,1,:2]
    q = bank[:,t-2,:2]
    move = bank[:,t-1,:2]-q
    v = z[:,:2]-p
    d = norm(p[:,None]-q)
    a = unit(move)
    reach = (x[:,1,2]-z[:,2])[:,None,None]
    out = [z]
    def marked(pos):
        i,j = np.clip(np.rint(pos),0,1354).astype(int).transpose(2,0,1)
        return mask[j,i]
    for bearing in (a[None],unit(v)[:,None]):
        # Translate identical vectors from both parent centers.
        loss = np.zeros_like(d)
        for r in np.arange(1,9)/8:
            step = r*reach*bearing
            loss += marked(p[:,None]+step)!=marked(q[None]+step)
        for width in (35,70):
            w = np.exp(-.5*(d/width)**2)
            def vote(w):
                return w@a/(.25+w.sum(1,keepdims=True))
            diff = vote(w*np.exp(-loss/2))-vote(w)
            for gain in (.4,-.4):
                step = unit(unit(v)+gain*diff)*norm(v)[:,None]
                out.append(np.c_[p+step,z[:,2]])
    return np.stack(out,1)


def evaluate(k,t,s,rotations=(0,),method=predict):
    mask = hybrid.layers(k)[1].astype(bool)
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,t,s):
        ref = list(ladder.phase.options(b,x,z,t))[ladder.INDEX[k,t]]
        variants = []
        for r in rotations:
            calls = method(np.rot90(mask,r),b,x,ref,t)
            variants.append(np.column_stack([score(c,y) for c in calls.transpose(1,0,2)]))
        rows.append(np.stack(variants,2))
    return np.concatenate(rows)


def run(k,t,method=predict):
    dev = np.vstack([evaluate(k,t,s,method=method) for s in ladder.phase.TRAIN])
    indices = [2,5,6,8,11,12] if method is predict else list(range(1,9))
    best = indices[np.argmax(dev[:,indices,0].mean(0))]
    control = best-1 if method is predict and best in (5,11) else 0
    first,second,hand = [evaluate(k,t,s,range(4),method) for s in ladder.TEST]
    test = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,t,"S30S1",method=method),dev,test[:,:,:1]])
    print(k,t,best,control,flush=True)
    for label,a in (("mixed",mixed),("S31",test),("latest",second),("hand",hand)):
        print(label,*[ladder.summary(a[:,j,0]) for j in (0,control,best)],
              "vs control",np.round((a[:,best]-a[:,control]).mean(0)*100,3),flush=True)


def coverage(k):
    mask = hybrid.layers(k)[1].astype(bool)
    total = 0
    for s in ladder.TEST[:2]:
        for b,x,_,_ref,_ in ladder.phase.batches(k,3,s):
            p,q = x[:,1,:2],b[:,1,:2]
            near = norm(p[:,None]-q)<40
            blocked = cuts(mask,p,q)>0
            total += sum((near&blocked).any(1)&(near&~blocked).any(1))
    print(k,"R3 both groups within 40",total)


if __name__=="__main__":
    for k in ladder.phase.MAPS:
        coverage(k)
    for key in ladder.INDEX:
        run(*key)
        run(*key,path_options)
