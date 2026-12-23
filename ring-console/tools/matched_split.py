"""Control spatial coverage when testing public-split priority. Private replay."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from replay import forward_data,transfer_field,transfer_check
from replay.recent_heading import norm,score
if __package__:
    from . import source_mix as sm,fresh_local
else:
    import source_mix as sm,fresh_local


def match(public,latest,t,limit):
    # Maximum cardinality, then minimum total parent displacement.
    prev = np.flatnonzero(~latest)
    new = np.flatnonzero(latest)
    p = public[:,t-2,:2]
    distance = norm(p[prev,None]-p[new])
    cost = np.where(distance<=limit,distance,limit*(len(public)+1))
    i,j = linear_sum_assignment(cost)
    keep = distance[i,j]<=limit
    return prev[i[keep]],new[j[keep]],distance[i[keep],j[keep]]


def compare(k,t,s,limit=40):
    public,extra = transfer_field.banks(k,s)
    paths,_,_,aliases = forward_data._snapshot(k)
    allowed = forward_data.PUBLIC if s=="gameplay" else forward_data.TRAIN_FOR[s]
    groups = [a for a in aliases if a and a<=set(allowed)]
    latest = np.array([a=={allowed[-1]} for a in groups])
    np.testing.assert_array_equal(public,paths[[bool(a) and a<=set(allowed) for a in aliases]])
    if s=="gameplay":
        hand,_ = fresh_local.collect(k,t)
        x,y = hand[:,:2],hand[:,2]
    else:
        _,pairs,reveals = zip(*transfer_check.inputs(k,t,s))
        x,y = np.array(pairs),np.array(reveals)
        assert not any(s in a for a in groups)
    i,j,d = match(public,latest,t,limit)
    def call(remove):
        return sm.forecast(k,t,s,x,np.delete(public,remove,axis=0),extra)
    old,recent,full = call(j),call(i),call([])
    # Same training count per fit; mix the forecasts instead of the rows.
    both = (old+recent)/2
    tilt = full+.5*(recent-old)
    p = x[:,1,:2]
    room = x[:,1,2]-full[:,2]
    tilt[:,2] = full[:,2]
    tilt[:,:2] = p+(tilt[:,:2]-p)/np.maximum(1,norm(tilt[:,:2]-p)/room)[:,None]
    vals = np.column_stack([score(c,y) for c in (old,recent,full,both,tilt)])
    print(k,t,s,limit,"pairs",len(i),"median",round(float(np.median(d)),1) if len(i) else None,
          "means",np.round(vals.mean(0)*100,3),"recent wins/losses",
          sum(vals[:,1]>vals[:,0]),sum(vals[:,1]<vals[:,0]),flush=True)
    return vals


def run(k,t,limit=40):
    a,b,h = [compare(k,t,s,limit) for s in sm.ladder.TEST]
    combined = np.vstack([a,b])
    print(k,t,"S31",*[sm.ladder.summary(v) for v in combined.T],flush=True)
    return combined,h


def sp4(x,s="gameplay",limit=40):
    """Return research, sector, recent and recent+sector. No outcomes used."""
    if __package__:
        from . import sector_vote
    else:
        import sector_vote
    public,extra = transfer_field.banks("SP",s)
    paths,_,_,aliases = forward_data._snapshot("SP")
    allowed = forward_data.PUBLIC if s=="gameplay" else forward_data.TRAIN_FOR[s]
    latest = np.array([a=={allowed[-1]} for a in aliases if a and a<=set(allowed)])
    i,_,_ = match(public,latest,4,limit)
    def two(bank):
        z = sm.forecast("SP",4,s,x,bank,extra)
        return sector_vote.predict(np.vstack([bank,extra]),x,z,4)[:,[0,3]]
    return np.concatenate([two(public),two(np.delete(public,i,axis=0))],1)


def audit_sp4():
    from replay import gap_travel_check
    def check(s):
        if s=="gameplay":
            a,_ = fresh_local.collect("SP",4)
            x,y = a[:,:2],a[:,2]
        else:
            _,x,y = next(gap_travel_check.cases("SP",4,s))
        z = sp4(x,s)
        return fresh_local.scores(z,y)
    first,second,hand = [check(s) for s in sm.ladder.TEST]
    for label,a in (("S31",np.vstack([first,second])),("latest",second),("hand",hand)):
        print(label,*[sm.ladder.summary(v) for v in a.T])
        if label=="hand":
            print((100*a).round(2))

def stress_sp4():
    from replay import gap_travel_check
    rng = np.random.default_rng(2401)
    trials = []
    for s in sm.ladder.TEST[:2]:
        _,x,y = next(gap_travel_check.cases("SP",4,s))
        q = np.tile(x,(33,1,1))
        q[len(x):] += rng.normal(size=q[len(x):].shape)*[2,2,1]
        z = sp4(q,s)
        trials.append(fresh_local.scores(z,np.tile(y,(33,1))).reshape(33,len(x),4))
    a = np.concatenate(trials,axis=1)
    for j in (0,1):
        delta = a[0,:,3]-a[0,:,j]
        ci = np.percentile(rng.choice(delta,(5000,len(delta))).mean(1)*100,[2.5,97.5])
        old,new = a[1:,:,j],a[1:,:,3]
        print("control",j,"interval",ci.round(3),"wins/hit/severe nonloss",
              sum(new.mean(1)>old.mean(1)),sum((new>=.8).sum(1)>=(old>=.8).sum(1)),
              sum((new<.3).sum(1)<=(old<.3).sum(1)))
    # Tournament transfer with S30 public history only; never train on ALGS.
    rows,full_rows = [],[]
    for s in ("PL","Playoffs"):
        bank,x,y = next(gap_travel_check.cases("SP",4,s))
        paths,_,_,aliases = forward_data._snapshot("SP")
        recent = np.array([a=={"S30S2"} for a in aliases if a and a<=set(forward_data.TRAIN_FOR[s])])
        assert len(recent)==len(bank)
        i,_,_ = match(bank,recent,4,40)
        from replay import grid_learning_curve
        if __package__:
            from . import sector_vote
        else:
            import sector_vote
        def compact(b):
            z = grid_learning_curve.estimate("SP",4,b,x)
            return sector_vote.predict(b,x,z,4)[:,[0,3]]
        calls = np.concatenate([compact(bank),compact(np.delete(bank,i,axis=0))],1)
        rows.append(fresh_local.scores(calls,y))
        def complete(b):
            z = sm.forecast("SP",4,s,x,b,b[:0])
            return sector_vote.predict(b,x,z,4)[:,[0,3]]
        full_rows.append(fresh_local.scores(np.concatenate(
            [complete(bank),complete(np.delete(bank,i,axis=0))],1),y))
        print(s,*[sm.ladder.summary(v) for v in rows[-1].T])
    print("transfer",*[sm.ladder.summary(v) for v in np.vstack(rows).T])
    print("full transfer",*[sm.ladder.summary(v) for v in np.vstack(full_rows).T])
    # With only one eligible public split there is no older counterpart.
    early = np.vstack([sector_vote.evaluate("SP",4,s)[:,[0,3]]
                       for s in ("S30S1","S30S2")])
    mixed = np.vstack([early[:,[0,1,0,1]],*full_rows,a[0]])
    assert len(mixed)==284
    print("mixed",*[sm.ladder.summary(v) for v in mixed.T])

if __name__=="__main__":
    for key in sm.ladder.INDEX:
        run(*key)
    audit_sp4()
    stress_sp4()
