"""Offline replay with project root and this directory on sys.path."""
from travel_distance import *
from replay.sector_trial import comparators
from replay.evaluate import metrics

def sha(x):
    return hashlib.sha256(x).hexdigest()


def shortlists():
    cache = FOLDER.parent/'opening_paths_v1/select50/unified1'
    out = {}
    for row in csv.DictReader((base/'spl-fixed-lock.csv').open()):
        k = row['map']
        path = cache/('spl-fixed-'+k+row['split']+'.npz')
        assert sha(path.read_bytes()) == row['sha256']
        with np.load(path) as z:
            assert z['p'].shape == (int(row['n']),51,3,3)
            for i,p,j in zip(z['ids'],z['p'],z['current'],strict=True):
                assert (k,i) not in out and 0<=j<=50
                out[k,i] = (p[:50],p[j],row['split']=='True')
    return out


def calls(h,f,t,d,short):
    c = h[-1,:2]
    delta = f[:2]-c
    choices = dict(frozen=f)
    for label,key in [('median','median'),('combined','ETB'),('specific','EB' if t==4 else 'ET')]:
        choices[label] = np.r_[c+delta*d[key]/norm(delta),f[2]] if norm(delta)>1e-8 else f
    if short is not None:
        pool,cur,_ = short
        q = pool[:,t-3]
        # New pick for each target, untouched circles. Only current observed parent needed.
        choices['current'] = cur[t-3]
        choices['distance50'] = q[np.argmin(abs(norm(q[:,:2]-c)-d['ETB']))]
        choices['median50'] = q[np.argmin(abs(norm(q[:,:2]-c)-d['median']))]
    return choices


def run():
    locks = shortlists()
    manifest = json.loads((base/'travel-reference.json').read_bytes())
    saved = {(r['k'],r['id'],r['t']):r['row']['terrain_v4' if r['k']=='ED' else 'hybrid2'][4:]
             for r in json.loads((FOLDER/'results.json').read_bytes()) if r['t'] in [4,5]}
    data = {}
    for (k,s,t),(_,ids,p,_,_) in inputs():
        if t in [4,5]:
            data.setdefault((k,t),[]).extend(zip([s]*len(p),ids,p))
    results = []
    for (k,t),games in data.items():
        splits,ids,paths = zip(*games)
        assert len(set(ids))==len(ids)
        p = np.stack(paths)
        train = np.isin(splits,ref)
        h = p[:,:-1]
        room = h[:,-1,2]/2
        y = norm(p[train,-1,:2]-p[train,-2,:2])/room[train]
        pred = predict(h,terrain(k),train,y,y*room[train]>=.9*(p[train,-2,2]-p[train,-1,2]))
        assert sha(np.stack(list(pred.values()))[:,~train].tobytes())==manifest[k+str(t)]['predictions']
        for j,(s,i,path) in enumerate(games):
            if train[j]:
                continue
            if s=='S31S1':
                f = comparators(k,h[j],t,'dev')['terrain_v4' if k=='ED' else 'hybrid2']
            else:
                f = saved[k,i,t]
            short = locks.get((k,i))
            assert (short is None and s=='hand') or short[2]==(s=='S31S1')
            d = {key:z[j,0]*room[j] for key,z in pred.items()}
            choices = calls(h[j],np.asarray(f),t,d,short)
            scores = {}
            for name,v in choices.items():
                m = metrics(v,path[-1])
                scores[name] = [m['overlap'],m['px'],m['error']<=.5,
                                norm(v[:2]-path[-2,:2])+v[2]>path[-2,2]+1e-5]
            results.append((k,t,s,scores))
    return results


def report(rows):
    with (base/'travel-overlap.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('map ring split method n iou center_px half_rate outside_parent baseline delta low high wins losses'.split())
        for k in ['All','WE','SP','ED']:
            for t in (4,5):
                for group,ss in groups.items():
                    sub = [r[-1] for r in rows if k in ['All',r[0]] and t==r[1] and r[2] in ss]
                    for name in ['frozen','median','combined','specific','current','median50','distance50','paired50']:
                        key = 'distance50' if name=='paired50' else name
                        valid = [v for v in sub if key in v]
                        n = len(valid)
                        if not n:
                            continue
                        if k=='All' and group=='archive':
                            assert n==193
                        refname = 'median50' if name=='paired50' else 'current' if name in ('current','median50','distance50') else 'frozen'
                        a = np.array([v[key] for v in valid])
                        diff = a[:,0]-[v[refname][0] for v in valid]
                        ci = np.percentile(np.random.default_rng(413).choice(diff,(4000,n)).mean(1),[2.5,97.5]) if n>=10 else ['NA']*2
                        w.writerow([k,'R'+str(t),group,name,n,*np.round(a[:,:3].mean(0),6),int(a[:,3].sum()),
                                    refname,round(diff.mean(),6),*[round(x,6) if x!='NA' else x for x in ci],
                                    sum(diff>1e-8),sum(diff< -1e-8)])


if __name__=='__main__':
    report(run())
