"""Can visible local disagreement predict when to trust the moving origin?"""
import numpy as np
from replay.recent_heading import norm,unit,score
if __package__:
    from . import rolling_origin as ro
else:
    import rolling_origin as ro


def vote(b,pair,z,c):
    p = pair[:,1,:2]
    q = b[:,2,:2]
    history = unit(b[:,3,:2]-q)
    d = norm(p[:,None]-q)
    prior = unit(z[:,:2]-p)
    change = unit(c[:,:2]-z[:,:2])
    values = []
    for width in (25.,60.):
        w = np.exp(-.5*(d/width)**2)
        mean = w@history/(.25+w.sum(1,keepdims=True))
        uncertain = (mean*prior).sum(1)<.35
        supported = (mean*change).sum(1)>0
        values.extend([uncertain,supported,uncertain&supported])
    return values


def replay(k,s):
    prefix = ro.pv.prefixes(k,4,s)
    rows = []
    for b,x,y,z,_ in ro.pv.ladder.phase.batches(k,4,s):
        a = prefix[len(rows):len(rows)+len(y)]
        np.testing.assert_allclose(a[:,-2:],x)
        c = list(ro.options(b,a,z,4))[12 if k=="WE" else 8]
        gates = vote(b,x,z,c)
        ref,alt = score(z,y),score(c,y)
        rows.extend(np.column_stack([ref,alt]+[np.where(g,alt,ref) for g in gates]))
    return np.vstack(rows)


def report(k):
    ladder = ro.pv.ladder
    dev = np.vstack([replay(k,s) for s in ladder.phase.TRAIN])
    pick = 2+dev[:,2:].mean(0).argmax()
    print(k,pick,(100*dev.mean(0)).round(3))
    first,second,hand = [replay(k,s) for s in ladder.TEST]
    archive = np.vstack([replay(k,"S30S1"),dev,first,second])
    z,c = archive[:,:2].T
    rescued = (z<.30)&(c>=.30)
    print("rescued",sum(rescued),"median gain",100*np.median((c-z)[rescued]),
          "best final",100*c[rescued].max())
    for cut in (.2,.25,.3,.35,.4,.5,.6,.8):
        print(cut,sum(z>=cut),sum(c>=cut))
    for a in (archive,np.vstack([first,second]),first,second,hand):
        print([ladder.summary(v) for v in a[:,[0,1,pick]].T])


if __name__=="__main__":
    for key in ("WE","SP"):
        report(key)
