"""Adaptive V1 scoring core for research. Run with NumPy for a synthetic smoke test.

Expects candidate features, not screenshots. The match feed and labels stay private.
Each p supplies head [9,64,7*17], radial [9,7*10], z [513 complex centers],
and r (child radius). Each training row also needs game, target, group and
y [513 IoUs]. Row 0 is the center; other rows correspond to eight pull distances.
"""
import math
import numpy as np

MAPS = ('WE','SP','ED')


def require(condition,message):
    if not condition:
        raise ValueError(message)


def circle(p,i):
    z=p['z'][i]
    return [float(z.real),float(z.imag),float(p['r'])]


EARLY = {'hand','manual_calls','holdout','provisional','fresh_vector'}
REACH = np.arange(9)/8
ANGLE = np.exp(2j*np.pi*np.arange(64)/64)
DIST = np.broadcast_to(REACH[:,None], (9,64))
VECTORS = DIST*ANGLE
INDEX = np.vstack([np.zeros(64,dtype=int),np.arange(1,513).reshape(8,64)])
# Penalize map and stage deviations relative to common effects, not unpooled tiny fits.
HEAD = ('last','oppositeAfterTurn','earlier','towardCenter','outwardNearEdge',
        'followAfterLongPull','followFar','straightAxis','open','connected','clearance',
        'freeCenter','future','backward','vote','switch','consensusFollow')
RANGE = ('distance','midrange','rim','previousTravel','turnTravel','edgeTravel',
         'confidenceTravel','voteTravel','terrainGain','futureGain')
SPECS = dict(iterations=3, penalty=.06, hit=.8, hitWeight=.25, mix=.5,
             spacing=.35, grouping='map + stage offsets, 0.40 x columns',
             choice='mean IoU across five match-held-out development folds, ties earlier',
             headNames=list(HEAD), lengthNames=list(RANGE), axes=64, steps=8)


def panel(values):
    return values[INDEX]


def center(x, axis):
    return x-x.mean(axis=axis,keepdims=True)


def context(base, m, t):
    """Shared columns then three map and three round blocks with stronger shrinkage."""
    return np.concatenate([base]+[base*(.4*(m==i)) for i in MAPS]
                          +[base*(.4*(t==i)) for i in (3,4,5)],axis=-1)


def solve(x,y,w,reg):
    # Normalize total influence within each transition, not by number of hits.
    w=w/w.sum(axis=tuple(range(1,w.ndim)),keepdims=True)
    flat=x.reshape(-1,x.shape[-1])
    weights=w.ravel()
    a=flat.T@(flat*weights[:,None])/len(w)
    b=flat.T@(weights*y.ravel())/len(w)
    return np.linalg.solve(a+reg*np.eye(len(b)),b)


def fit(rows):
    """Train the two components of target utility separately, then mine training errors."""
    require(rows and all(r['group'] in EARLY for r in rows),'development captures only')
    require(len({(r['game'],r['target']) for r in rows})==len(rows),'duplicate move')
    h=np.stack([r['p']['head'] for r in rows])
    d=np.stack([r['p']['radial'] for r in rows])
    y=np.stack([panel(r['y']) for r in rows])
    require(np.isfinite(y).all() and np.all((0<=y)&(y<=1.000001)),'invalid IoU')
    # Soft labels retain near misses. Reach targets average across all headings,
    # direction targets compare candidates at exactly the same reach, never oracle reach.
    u=y+SPECS['hitWeight']*(y>=SPECS['hit'])
    angular=center(u,2)
    radial=center(u.mean(2),1)
    wh=np.ones_like(angular)
    wd=np.ones_like(radial)
    models=[]
    for it in range(SPECS['iterations']):
        ah=solve(h,angular,wh,SPECS['penalty'])
        ad=solve(d,radial,wd,SPECS['penalty']/4)
        models.append(dict(iteration=it,head=ah.tolist(),radial=ad.tolist()))
        # Refit with emphasis on missed hits and on proposals ranked high in error.
        # Bounded weights; retain the full candidate set so easy cases cannot disappear.
        err=angular-h@ah
        wh=1.+np.minimum(2.,4*abs(err))+.75*(y>=SPECS['hit'])
        wd=1.+np.minimum(2.,6*abs(radial-d@ad))
    return models


def decision(p,utility):
    """A single pick and diagnostics. No access to a target or evaluation score."""
    require(utility.shape==(513,) and np.isfinite(utility).all(),'invalid utilities')
    order=np.argsort(-utility,kind='stable')
    shortlist=[]
    for i in order:
        if all(abs(p['z'][i]-p['z'][j])>=SPECS['spacing']*p['r'] for j in shortlist):
            shortlist.append(int(i))
            if len(shortlist)==5:
                break
    k=shortlist[0]
    return dict(circle=circle(p,k),index=k,shortlist=shortlist,
                gap=float(utility[k]-utility[shortlist[1]]) if len(shortlist)>1 else None)


def predict(p,model,without=()):
    """Pure inference. 'without' masks named groups for diagnostics, not refitting."""
    def coeff(key,names):
        weights=np.asarray(model[key],dtype=float).reshape(7,len(names)).copy()
        if 'local' in without:
            weights[1:]=0.
        for i,name in enumerate(names):
            if name in without:
                weights[:,i]=0.
        return weights.ravel()
    h=p['head']@coeff('head',HEAD)
    d=p['radial']@coeff('radial',RANGE)
    utility=h+d[:,None]
    result=decision(p,np.r_[d[0],utility[1:].ravel()])
    i=result['index']
    r=int(math.ceil(i/64))
    result.update(directionScore=float(h[r,(i-1)%64]),reachScore=float(d[r]),
                  reach=float(REACH[r]),unconditionalReach=float(REACH[d.argmax()]))
    return result


def blend(model_call,v5_call):
    """Prespecified diagnostic for compatible prefixes only; no V5 feedback to fit()."""
    a=SPECS['mix']
    return [(1-a)*x+a*y for x,y in zip(model_call,v5_call,strict=True)]



if __name__=='__main__':
    # Synthetic feature tensor exercises the two heads without historical inputs.
    z = np.r_[0j,VECTORS[1:].ravel()]
    head = np.zeros((9,64,len(HEAD)))
    head[:,:,0] = VECTORS.real
    radial = np.zeros((9,len(RANGE)))
    radial[:,0] = REACH
    p = dict(head=context(center(head,1),'WE',3), radial=context(center(radial,0),'WE',3),
             z=z,r=.6)
    row = dict(p=p,game='demo',group='hand',target=3,y=(1+z.real)/2)
    for model in fit([row]):
        pick = predict(p,model)
        require(pick['index']==449 and len(pick['shortlist'])==5,'unexpected ranking')
        print('Pass',model['iteration']+1,'synthetic pick:',pick['circle'])
