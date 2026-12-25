"""Run with private replay package on PYTHONPATH. No live model or candidate changes."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from replay.sector_trial import FOLDER, inputs, terrain

base = Path(__file__).parent
ref = ('S30S1','S30S2')
groups = dict(dev=['S31S1'], public=['S31S2'], PL=['PL'], Playoffs=['Playoffs'],
              ALGS=['PL','Playoffs'], archive=['S31S2','PL','Playoffs'], hand=['hand'])
rules = ['median','L','E','T','B','ET','EB','TB','ETB']
norm = lambda x: np.linalg.norm(x,axis=-1)


def features(h,mask):
    # Only known circles. Full angular averages, no heading selection.
    p = h[:,:2]
    r = h[:,2]
    room = r[-1]/2
    past = norm(np.diff(p,axis=0)) / -np.diff(r)
    a,b = past[-2:] >= .9
    edge = [float(b),float(a and b)]
    angle = np.arange(180)*np.pi/90
    rays = np.stack([np.cos(angle),np.sin(angle)],1)
    x,y = np.rint(p[-1]+room*np.array([.25,.5,.75,1])[:,None,None]*rays).astype(int).T
    assert min(x.min(),y.min())>=0 and max(x.max(),y.max())<len(mask)
    land = mask[y,x].mean(0)
    # Room in pixels, unused slack from prior step and since R2, net displacement fraction.
    net = norm(p[-1]-p[1])
    budget = [room,(r[-2]-r[-1]-norm(p[-1]-p[-2]))/room,
              (r[1]-r[-1]-net)/room,net/(r[1]-r[-1])]
    return dict(L=edge[:1],E=edge,T=land,B=budget)


def predict(hist,mask,train,y,labels):
    feat = [features(h,mask) for h in hist]
    dist = {}
    for key in 'LETB':
        x = np.array([f[key] for f in feat])
        bank = x[train]
        scale = bank.std(0)
        scale[scale<1e-8] = 1
        dist[key] = (((x[:,None]-bank)/scale)**2).mean(2)
    out = {}
    for key in rules:
        d = sum(dist[k] for k in key) if key!='median' else np.zeros_like(dist['E'])
        keep = d<=np.partition(d,19,axis=1)[:,19,None]+1e-10
        z = np.where(keep,y[None,:],np.nan)
        out[key] = np.c_[np.nanmedian(z,1).clip(0,1),keep@labels.astype(float)/keep.sum(1)]
    return out


def main():
    saved = {(r['k'],r['id'],r['t']):r['row']['terrain_v4' if r['k']=='ED' else 'hybrid2'][4:]
             for r in json.loads((FOLDER/'results.json').read_bytes()) if r['t'] in [4,5]}
    data = {}
    for (k,s,t),(_,ids,p,_,_) in inputs():
        if t in [4,5]:
            data.setdefault((k,t),[]).extend(zip([s]*len(p),ids,p))
    rows = []
    manifest = {}
    for (k,t),games in data.items():
        splits,ids,paths = zip(*games)
        assert len(set(ids))==len(ids)
        p = np.stack(paths)
        assert len(np.unique(p.reshape(len(p),-1),axis=0))==len(p)
        train = np.isin(splits,ref)
        mask = terrain(k)
        h = p[:,:-1]
        room = h[:,-1,2]/2
        ytrain = norm(p[train,-1,:2]-p[train,-2,:2])/room[train]
        pred = predict(h,mask,train,ytrain,ytrain*room[train]>=.9*(p[train,-2,2]-p[train,-1,2]))
        digest = lambda a: hashlib.sha256(a.tobytes()).hexdigest()
        manifest[k+str(t)] = dict(reference={s:splits.count(s) for s in ref},
            mask=digest(mask),referencePaths=digest(p[train]),
            predictions=digest(np.stack(list(pred.values()))[:,~train]))
        for j,(s,i,path) in enumerate(games):
            if train[j]:
                continue
            parent,child = path[-2:]
            actual = norm(child[:2]-parent[:2])
            label = actual >= .9*(parent[2]-child[2])
            frozen = np.nan if s=='S31S1' else norm(np.array(saved[k,i,t])[:2]-parent[:2])
            v = {name:[abs(z[j,0]*room[j]-actual),(z[j,1]-float(label))**2,
                       z[j,0]*room[j]-actual] for name,z in pred.items()}
            v['frozen'] = [abs(frozen-actual),np.nan,frozen-actual]
            rows.append((k,t,s,room[j],label,v))
    (base/'travel-reference.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (base/'travel-distance.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('map ring split rule n edges mae_px mae_fraction bias_px brier gain_median low high gain_frozen low_f high_f'.split())
        for k in ['All','WE','SP','ED']:
            for t in (4,5):
                for group,ss in groups.items():
                    sub = [v for v in rows if k in ['All',v[0]] and v[1]==t and v[2] in ss]
                    n = len(sub)
                    if not n:
                        continue
                    if group=='archive' and k=='All':
                        assert n==193
                    vals = {name:np.array([v[-1][name] for v in sub]).T for name in [*rules,'frozen']}
                    samples = np.random.default_rng(413).integers(n,size=(4000,n))
                    def gain(x):
                        return [x.mean(),*(np.percentile(x[samples].mean(1),[2.5,97.5]) if n>=10 else [np.nan]*2)]
                    for name,(e,b,d) in vals.items():
                        if group=='dev' and name=='frozen':
                            continue
                        metrics = [e.mean(),(e/[v[3] for v in sub]).mean(),d.mean(),b.mean(),
                                   *gain(vals['median'][0]-e),*gain(vals['frozen'][0]-e)]
                        w.writerow([k,'R'+str(t),group,name,n,sum(v[4] for v in sub),
                                    *[round(float(x),6) if np.isfinite(x) else 'NA' for x in metrics]])


if __name__=='__main__':
    main()
