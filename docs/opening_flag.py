"""Read-only opening audit. Run from private replay root using runpy.run_path."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
from replay.sector_trial import FOLDER, OUT, inputs, CENTER
from replay.evaluate import metrics

base = Path(__file__).parent
norm = lambda x: np.linalg.norm(x,axis=-1)
splits = dict(S30S1=['S30S1'],S30S2=['S30S2'],dev=['S31S1'],public=['S31S2'],
              PL=['PL'],Playoffs=['Playoffs'],ALGS=['PL','Playoffs'],
              archive=['PL','Playoffs','S31S2'],hand=['hand'])


def travel(p):
    return norm(np.diff(p[:,:2],axis=0)) / -np.diff(p[:,2])


def geometry(h):
    a,b = h[:,:2]-CENTER
    v = b-a
    cosine = a@v/max(1e-9,norm(a)*norm(v))
    return np.array([travel(h)[0],norm(a)/h[0,2],norm(b)/h[1,2],cosine])


def cover(q,y):
    iou = metrics(q,y)['overlap']
    return iou/(1+iou)*(1+(q[2]/y[2])**2)


def observed():
    frozen = {}
    for r in csv.DictReader((base/'spl-fixed-lock.csv').open()):
        f = OUT/'opening_paths_v1/select50/unified1'/('spl-fixed-'+r['map']+r['split']+'.npz')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
        with np.load(f) as z:
            assert (z['recursive']==50).all()
            frozen.update({(r['map'],i):v for i,v in zip(z['ids'],z['p'][:,50])})
    one = {(r['k'],r['id'],r['t']):r['row']['terrain_v4' if r['k']=='ED' else 'hybrid2'][4:]
           for r in json.loads((FOLDER/'results.json').read_bytes())}
    rows = []
    for (k,s,t),(_,ids,paths,_,_) in inputs():
        if t!=5:
            continue
        for i,p in zip(ids,paths):
            o = frozen.get((k,i))
            v = [one.get((k,i,j)) for j in (3,4,5)]
            records = {}
            for name,pred in [('opening',o),('updated',v)]:
                if pred is None or any(q is None for q in pred):
                    continue
                records[name] = np.array([[cover(q,y),float(norm(q[:2]-y[:2])<=y[2]/2),
                                           metrics(q,y)['overlap']] for q,y in zip(pred,p[2:])])
            rows.append((k,s,geometry(p[:2]),travel(p),records))
    return rows


def live():
    root = Path('replay/WE-b00fc254')
    data = [json.loads(Path(str(root)+'-'+f+'.json').read_bytes()) for f in
            ['blind','R3-R4','R4-R5','R5-result']]
    h = np.array(data[0]['observed'])
    y = [np.array(d['observed'][-1]) for d in data[1:]]
    step = [d[f'R{j}scores']['hybrid2']['actualCovered'] for j,d in enumerate(data[1:],3)]
    rec = [cover(q,b) for q,b in zip(data[0]['recursive345'],y)]
    print('case',geometry(h),step,np.mean(step),rec,np.mean(rec))
    return geometry(h),np.mean(rec),np.mean(step)


def main():
    rows = observed()
    case,rec,step = live()
    flags = {}
    for k in ['WE','SP','ED']:
        dev = [r for r in rows if r[0]==k and r[1]=='S31S1']
        X = np.stack([r[2] for r in dev])
        score = np.array([r[4]['opening'][:,1].min() for r in dev])
        def flag(x):
            z = np.argsort(norm((X-x)/X.std(0)),kind='stable')[:20]
            return score[z].mean(),np.mean([dev[j][4]['opening'][:,0].mean() for j in z])
        avg = np.mean([r[4]['opening'][:,0].mean() for r in dev])
        if k=='WE':
            print('case prior',flag(case),'dev rate',score.mean(),avg)
        for i,(m,s,x,tr,v) in enumerate(rows):
            if k!=m:
                continue
            similar = (abs(x-case)<=[.05,.15,.25,.25]).all()
            f = dict(all=True,edge=x[0]>=.9,similar=similar,threeEdges=(tr[:3]>=.9).all())
            if s!='S31S1':
                rate,mu = flag(x)
                f['confidence'] = rate>score.mean()
                f['meanFlag'] = mu>avg
            flags[i]=f
    for rule in ('confidence','meanFlag','threeEdges'):
        a,b = [np.array([r[-1]['opening'][:,0].mean() for i,r in enumerate(rows)
                         if r[1] in splits['archive'] and flags[i][rule]==v]) for v in (True,False)]
        rng = np.random.default_rng(701)
        print(rule,np.percentile(rng.choice(a,(5000,len(a))).mean(1)-
                                 rng.choice(b,(5000,len(b))).mean(1),[2.5,97.5]))
    with (base/'opening-flag.csv').open('w',newline='') as file:
        w = csv.writer(file,lineterminator='\n')
        w.writerow('map split rule value method target n mean_coverage mean_iou half_hits coverage90 beats_live triple_count'.split())
        for k in ['All','WE','SP','ED']:
            for label,ss in splits.items():
                indices = [i for i,r in enumerate(rows) if k in ('All',r[0]) and r[1] in ss]
                if not indices:
                    continue
                for rule in flags[indices[0]]:
                    for val in ([True] if rule=='all' else [True,False]):
                        ix = [i for i in indices if flags[i][rule]==val]
                        triple = sum(int(flags[i]['threeEdges']) for i in ix)
                        w.writerow([k,label,rule,int(val),'geometry','R2',len(ix),*['NA']*5,triple])
                        for method,threshold in [('opening',rec),('updated',step)]:
                            a = [rows[i][-1][method] for i in ix if method in rows[i][-1]]
                            if not a:
                                continue
                            a = np.stack(a)
                            for j,target in enumerate(['R3','R4','R5','chain']):
                                c,h,o = a.mean(1).T if j==3 else a[:,j].T
                                high = (a[:,:,0]>=.9).all(1) if j==3 else c>=.9
                                w.writerow([k,label,rule,int(val),method,target,len(a),
                                            round(c.mean(),6),round(o.mean(),6),int((h==1).sum()),
                                            int(high.sum()),int((c>threshold).sum()) if j==3 else 'NA','NA'])


if __name__=='__main__':
    main()
