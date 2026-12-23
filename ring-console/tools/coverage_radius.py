"""R3 distance-band ablation and a prospective collection queue. Private replay."""
import numpy as np
from replay import transfer_field, forward_data, grid_learning_curve
from replay.recent_heading import unit, norm, score

BANDS = ((0,40),(40,80),(80,160),(160,320))


def predict(k, bank, pair):
    return grid_learning_curve.estimate(k,3,bank,pair)


def audit(k, s, rng):
    pools = transfer_field.banks(k,s)
    bank = np.vstack(pools)
    _,x,y,_ = forward_data.cases(k,s,3)
    base = score(predict(k,bank,x),y)
    rows = []
    for i,pair in enumerate(x):
        d = norm(bank[:,1,:2]-pair[1,:2])
        out = []
        for low,high in BANDS:
            drop = (d>=low)&(d<high)
            if not drop.any():
                out.append([0,0,0])
                continue
            controls = []
            for pool,mask in zip(pools,np.split(drop,[len(pools[0])])):
                remote = norm(pool[:,1,:2]-pair[1,:2])>=max(160,high)
                indices = np.flatnonzero(remote)
                if len(indices)<mask.sum():
                    break
                controls.append(np.delete(pool,rng.choice(indices,mask.sum(),replace=False),axis=0))
            if len(controls)<2:
                out.append([np.nan]*3)
                continue
            def loss(b):
                return 100*(base[i]-score(predict(k,b,pair[None]),y[i:i+1])[0])
            out.append([drop.sum(),loss(bank[~drop]),loss(np.vstack(controls))])
        rows.append(out)
    return np.asarray(rows)


def priority(source, centers):
    # Select regions before using any outcome at the evaluated time.
    d = norm(centers[:,None]-source[:,1,:2])
    nearby = d<40
    count = nearby.sum(1)
    u = unit(source[:,2,:2]-source[:,1,:2])
    agreement = norm(nearby@u)/np.maximum(1,count)
    return count, agreement


def report(k):
    rng = np.random.default_rng(3145)
    a = np.vstack([audit(k,s,rng) for s in ("S31S1","S31S2")])
    for band,rows in zip(BANDS,a.transpose(1,0,2)):
        valid = rows[np.isfinite(rows[:,0])]
        active = valid[valid[:,0]>0]
        delta = active[:,1]-active[:,2]
        print(k,band,len(valid),len(active),"active count/loss/control",active.mean(0).round(3),
              "positive",sum(delta>0),"all loss",valid.mean(0).round(3),flush=True)

    # Revisit clusters around observed recent centers. No accuracy filter.
    bank = np.vstack(transfer_field.banks(k,"gameplay"))
    recent = np.vstack([forward_data.cases(k,s,3)[1] for s in ("S31S1","S31S2")])[:,1,:2]
    n,agreement = priority(bank,recent)
    # Highest priority to repeat visits with contradictory directions.
    picked = []
    for i in np.argsort(agreement,kind="stable"):
        if n[i]<3 or agreement[i]>=.8 or any(norm(recent[i]-p)<80 for p in picked):
            continue
        picked.append(recent[i])
        print(k,"divergent",recent[i].round(),n[i],round(agreement[i],3))
        if len(picked)==4:
            break
    print(k,"sparse",sum(n<3),"of",len(n))
    gaps = np.sort(norm(recent[:,None]-bank[:,1,:2]),axis=1)[:,2]
    picked = []
    for i in np.argsort(-gaps):
        if n[i]>=3 or any(norm(recent[i]-p)<80 for p in picked):
            continue
        picked.append(recent[i])
        print(k,"sparse",recent[i].round(),n[i],round(gaps[i],1))
        if len(picked)==4:
            break


def conflict(k,s):
    from replay import gap_travel_check
    rows = []
    for bank,x,y in gap_travel_check.cases(k,3,s):
        if s in ("S31S1","S31S2","gameplay"):
            bank = np.vstack(transfer_field.banks(k,s))
        n,agree = priority(bank,x[:,1,:2])
        active = (n>=3)&(agree<.8)
        base = predict(k,bank,x)
        filtered = base.copy()
        removed = base.copy()
        nearest = base.copy()
        for i in np.flatnonzero(active):
            pair = x[i:i+1]
            close = norm(bank[:,1,:2]-x[i,1,:2])<40
            incoming = unit(bank[:,1,:2]-bank[:,0,:2])
            query = unit(x[i,1,:2]-x[i,0,:2])
            opposed = (incoming@query)<0
            filtered[i] = predict(k,bank[~(close&opposed)],pair)[0]
            removed[i] = predict(k,bank[~close],pair)[0]
            keep = ~close
            idx = np.flatnonzero(close)
            order = np.argsort(-(incoming[idx]@query),kind="stable")
            keep[idx[order[:(len(idx)+1)//2]]] = True
            nearest[i] = predict(k,bank[keep],pair)[0]
        rows.append(np.column_stack([score(c,y) for c in (base,filtered,removed,nearest)]+[active]))
    return np.vstack(rows)


def compare(k):
    splits = ("S30S1","S30S2","PL","Playoffs","S31S1","S31S2","gameplay")
    data = [conflict(k,s) for s in splits]
    for name,a in (("mixed",np.vstack(data[:-1])),("S31",np.vstack(data[4:6])),("hand",data[-1])):
        print(k,name,len(a),int(a[:,-1].sum()),"IoU / hits / severe")
        for col in a[:,:-1].T:
            print(round(100*col.mean(),3),sum(col>=.8),sum(col<.3))


if __name__=="__main__":
    for key in ("WE","SP"):
        report(key)
        compare(key)
