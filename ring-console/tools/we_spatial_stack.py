"""Pair the dev-selected concentration gate with prior research candidates."""
import numpy as np
from unittest.mock import patch
from replay.recent_heading import score
if __package__:
    from . import we_angular_gp as g, we_conflict_refit as c, charlie_joint as j
else:
    import we_angular_gp as g, we_conflict_refit as c, charlie_joint as j


def forecast(t,x,s='gameplay'):
    from replay import transfer_field
    if t not in (4,5):
        raise ValueError('WE R4 or R5 only')
    b = np.vstack(transfer_field.banks('WE',s))
    z = g.f.frame_shift.forecast('WE',t,x,s)
    if t==4:
        with patch.object(c.field,'vectors',c.vectors):
            old = g.f.frame_shift.forecast('WE',t,x,s)
    else:
        old = dict(j.predictions(b,x,z))[100.,1.,.25]
    return z,old,list(g.predict(b,x,old,t,True))[4]


def stress(t):
    rng = np.random.default_rng(725)
    groups = []
    for s in g.f.ladder.TEST:
        _,x,y,_ = next((j if t==5 else bravo).batches(s))
        pairs = np.tile(x,(17,1,1))
        pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2,2,1]
        out = forecast(t,pairs,s)
        scores = np.stack([score(z,np.tile(y,(17,1))).reshape(17,-1) for z in out],axis=2)
        np.testing.assert_allclose(scores[0],evaluate(t,s))
        groups.append(scores)
    for a in [groups[2],np.concatenate(groups[:2],axis=1)]:
        d = a[0,:,2]-a[0,:,0]
        print(t,len(d),'CI',np.percentile(rng.choice(d,(5000,len(d))).mean(1)*100,[2.5,97.5]),
              'noise means',100*a[1:].mean((0,1)), 'hits',(a[1:]>=.8).sum(1).mean(0),
              'severe',(a[1:]<.3).sum(1).mean(0))


def evaluate(t,s):
    assert t in (4,5)
    def batches():
        return list(j.batches(s)) if t==5 else list(bravo.batches(s))
    rows = []
    base = batches()
    if t==4:
        with patch.object(c.field, 'vectors', c.vectors):
            prior = [row[3] for row in batches()]
    for i,(b,x,y,z) in enumerate(base):
        old = prior[i] if t==4 else dict(j.predictions(b,x,z))[100.,1.,.25]
        alt = list(g.predict(b,x,old,t,True))[4]
        rows.append(np.column_stack([score(call,y) for call in (z,old,alt)]))
    return np.vstack(rows)


if __package__:
    from . import bravo_we4 as bravo
else:
    import bravo_we4 as bravo


if __name__=='__main__':
    for t in (4,5):
        stress(t)
        hand = evaluate(t,'gameplay')
        recent = np.vstack([evaluate(t,s) for s in g.f.ladder.TEST[:2]])
        mixed = np.vstack([recent,*[evaluate(t,s) for s in ('S30S1',*g.f.ladder.phase.TRAIN)]])
        for a in (hand,recent,mixed):
            print(t,[g.f.ladder.summary(v) for v in a.T])
