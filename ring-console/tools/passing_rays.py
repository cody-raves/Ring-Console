"""Extend sparse support along other games' pull lines, R3 only."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def options(bank, x, ref):
    p = x[:, 1, :2]
    q = bank[:, 1, :2]
    move = bank[:, 2, :2]-q
    u = unit(move)
    offsets = p[:, None]-q
    distances = norm(offsets)
    sparse = (distances<=40).sum(1)<3
    along = (offsets*u).sum(2)
    across = norm(offsets-along[...,None]*u)
    # Only borrow from outside the local disk, with a finite line length.
    eligible = (distances>40)&(distances<=140)&(norm(move)>3)
    v = ref[:, :2]-p
    yield ref, sparse
    for sign in (1,-1):
        # Positive: observed move heads toward the current parent.
        valid = eligible & (sign*along>0)
        for width in (15.,35.):
            w = valid*np.exp(-.5*((across/width)**2+(along/85)**2))
            mass = w.sum(1,keepdims=True)
            vote = w@u/(1+mass)
            for shift in (vote,-vote):
                direction = unit(unit(v)+.35*shift)
                out = np.c_[p+norm(v)[:,None]*direction, ref[:,2]]
                active = sparse & (mass[:,0]>.25)
                out[~active] = ref[~active]
                np.testing.assert_allclose(norm(out[:,:2]-p),norm(v),atol=1e-6)
                yield out, active


def evaluate(k,s):
    rows = []
    for bank,x,y,z,_ in ladder.phase.batches(k,3,s):
        calls,masks = zip(*options(bank,x,z))
        a = np.column_stack([score(call,y) for call in calls])
        rows.append(np.column_stack([a,*masks]))
    return np.vstack(rows)


def report(name,a,i):
    print(name,ladder.summary(a[:,0]),ladder.summary(a[:,i]),"active",int(a[:,9+i].sum()),
          "improved",int((a[:,i]>a[:,0]+1e-7).sum()),flush=True)


def history_check(k,i):
    from replay import transfer_field
    if __package__:
        from .angle_loss import matched
    else:
        from angle_loss import matched
    for s in ladder.TEST[:2]:
        public,extra = transfer_field.banks(k,s)
        _,x,y,z,_ = next(ladder.phase.batches(k,3,s))
        rng = np.random.default_rng(8026)
        trials = []
        for rep in range(8):
            orders = [rng.permutation(len(a)) for a in (public,extra)]
            rows = []
            for fraction in (.5,.75,1.):
                if fraction==1 and rep:
                    rows.append(trials[0][-1])
                    continue
                a,b = [v[np.sort(order[:round(len(v)*fraction)])]
                       for order,v in zip(orders,(public,extra))]
                ref = matched(k,np.vstack([b,a]),x,len(b))
                if fraction==1:
                    np.testing.assert_allclose(ref,z)
                choices = list(options(np.vstack([a,b]),x,ref))
                alt,active = choices[i]
                rows.append([100*score(ref,y).mean(),100*score(alt,y).mean(),
                             choices[0][1].sum(),active.sum()])
            trials.append(rows)
        data = np.array(trials)
        print(k,s,"mean reference / revised / sparse / active",data.mean(0).round(3),
              "wins", (data[:,:,1]>data[:,:,0]).sum(0)[:2],flush=True)


def proximity_check(k):
    # Hold out one map quadrant at a time from the historical bank.
    # Compare removing equally many games outside that quadrant, by source.
    from replay import transfer_field
    if __package__:
        from .angle_loss import matched
    else:
        from angle_loss import matched
    def quadrant(x):
        return (x[:,1,0]>=677.5).astype(int)+2*(x[:,1,1]>=677.5)
    rng = np.random.default_rng(9941)
    for s in ladder.TEST[:2]:
        banks = transfer_field.banks(k,s)
        _,x,y,z,_ = next(ladder.phase.batches(k,3,s))
        rows = []
        for j in range(4):
            mask = quadrant(x)==j
            if not mask.any():
                continue
            scores = [score(z[mask],y[mask])]
            for rep in range(5):
                kept = []
                for bank in banks:
                    local = quadrant(bank)==j
                    assert local.sum()<=len(bank)//2
                    drop = np.flatnonzero(local) if rep==0 else rng.choice(
                        np.flatnonzero(~local),local.sum(),replace=False)
                    kept.append(np.delete(bank,drop,axis=0))
                a,b = kept
                call = matched(k,np.vstack([b,a]),x[mask],len(b))
                scores.append(score(call,y[mask]))
            rows.append(np.column_stack(scores))
        a = np.vstack(rows)
        assert len(a)==len(y)
        print(k,s,"full / omit local / omit remote x4",(100*a.mean(0)).round(2),flush=True)


def run(k):
    dev = np.vstack([evaluate(k,s) for s in ladder.phase.TRAIN])
    i = 1+int(dev[:,1:9].mean(0).argmax())
    print(k,i,"dev", (100*dev[:,:9].mean(0)).round(3))
    first,second,hand = [evaluate(k,s) for s in ladder.TEST]
    s31 = np.vstack([first,second])
    mixed = np.vstack([evaluate(k,"S30S1"),dev,s31])
    for name,group in (("mixed",mixed),("sparse",mixed[mixed[:,9]>0]),
                       ("S31",s31),("latest",second),("hand",hand)):
        report(name,group,i)
    history_check(k,i)
    proximity_check(k)


if __name__=="__main__":
    for key in ladder.phase.MAPS:
        run(key)
