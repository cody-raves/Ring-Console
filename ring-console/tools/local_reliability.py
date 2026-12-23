"""Independent map/phase local linear direction fit with leave-neighbor-out reliability."""
import json
from pathlib import Path
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def estimate(q, moves, p, width):
    delta = (q[None]-p[:, None])/width
    w = np.exp(-.5*(delta**2).sum(2))
    design = np.concatenate([np.ones_like(delta[:, :, :1]), delta], 2)
    left = (design*w[..., None]).transpose(0,2,1)
    inv = np.linalg.inv(left@design + np.diag([.1,1.,1.]))
    fit = inv@(left@moves)
    leverage = ((design@inv)*design).sum(2)*w
    # Deleted residual of each training neighbor for this local weighted fit.
    residual = norm(moves-design@fit)/np.maximum(1.-leverage,1e-7)
    reliability = (w*np.maximum(0.,1.-residual**2)).sum(1)/(1.+w.sum(1))
    return fit[:,0], reliability[:,None]


def candidates(bank,x,ref,t):
    yield ref
    q = bank[:,t-2,:2]
    moves = unit(bank[:,t-1,:2]-q)
    p = x[:,1,:2]
    v = ref[:,:2]-p
    for width in (25.,50.,85.):
        local, confidence = estimate(q,moves,p,width)
        for weight in (.35, confidence, confidence**2, -.35, -confidence, -confidence**2):
            direction = unit(unit(v)+weight*local)
            yield np.c_[p+direction*norm(v)[:,None],ref[:,2]]


def evaluate(k,t,split):
    rows = []
    for b,x,y,z,_ in ladder.phase.batches(k,t,split):
        if split == "manual":
            raise ValueError("Use fresh() for manual calls")
        rows.append(compare(k,t,b,x,y,z))
    return np.vstack(rows)


def compare(k,t,b,x,y,z):
    ref = next(c for i,c in enumerate(ladder.phase.options(b,x,z,t)) if i == ladder.INDEX[k,t])
    calls = list(candidates(b,x,ref,t))
    for c in calls:
        np.testing.assert_allclose(norm(c[:,:2]-x[:,1,:2]), norm(ref[:,:2]-x[:,1,:2]),atol=1e-7)
        np.testing.assert_array_equal(c[:,2],ref[:,2])
    return np.column_stack([score(c,y) for c in calls])


def fresh(k,t):
    from replay import combined_field, transfer_field, side_rank
    if __package__:
        from . import outward_probe
    else:
        import outward_probe
    records = [json.loads(f.read_text(encoding="utf-8-sig"))
               for f in sorted(Path("replay/manual_calls").glob("*.json"))]
    rows = [r for r in records if r["map"]==k and r["target"]==t and r["status"]=="scored"]
    if not rows:
        return None
    b = np.vstack(transfer_field.banks(k,"gameplay"))
    x = np.array([r["inputs"] for r in rows])
    z = combined_field.predict(k,t,x,"gameplay")
    if t==3:
        if k=="SP":
            z = side_rank.predict(x,z,"gameplay")
        z = outward_probe.extend(b,x,outward_probe.adjust(k,b,x,z))
    return compare(k,t,b,x,np.array([r["actual"] for r in rows]),z)


def main():
    for k,t in ladder.INDEX:
        train = np.vstack([evaluate(k,t,s) for s in ladder.phase.TRAIN])
        # Choose independently without using S31 or gameplay to select a setting.
        i = int(train.mean(0).argmax())
        first,second,hand = [evaluate(k,t,s) for s in ladder.TEST]
        public = np.vstack([first,second])
        mixed = np.vstack([evaluate(k,t,"S30S1"),train,public])
        print(k,t,"choice",i,"dev", (train[:,[0,i]].mean(0)*100).round(3))
        safe = True
        for name,a in [("mixed",mixed),("S31",public),("split1",first),("split2",second),
                       ("hand",hand),("manual",fresh(k,t))]:
            if a is None:
                continue
            ok = ladder.phase.guard(a,i)
            safe &= ok
            print(name,ladder.summary(a[:,0]),ladder.summary(a[:,i]),ok)
        print("review" if safe and i else "retain",flush=True)


if __name__ == "__main__":
    main()
