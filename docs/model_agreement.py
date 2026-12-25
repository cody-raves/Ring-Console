"""Run from private replay root via runpy.run_path(...,run_name='__main__')."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from replay.sector_trial import comparators, inputs, FOLDER, OUT, CENTER
from replay.evaluate import metrics

base = Path(__file__).parent
splits = dict(dev=['S31S1'],public=['S31S2'],PL=['PL'],Playoffs=['Playoffs'],
              ALGS=['PL','Playoffs'],archive=['S31S2','PL','Playoffs'],hand=['hand'])
norm = lambda v: np.linalg.norm(v,axis=-1)


def development():
    with np.load(OUT/'precision-replay-v1.npz') as z:
        orig = {(m,i,int(t)):v[0] for (m,i,t),v in zip(z['keys'],z['pred'])}
    data = {}
    for (m,s,t),(_,ids,p,_,_) in inputs():
        if s!='S31S1':
            continue
        for i,h in zip(ids,p):
            calls = comparators(m,h[:-1],t,'dev')
            calls['original'] = orig[m,i,t]
            data[m,i,t] = {k:np.asarray(v).tolist() for k,v in calls.items()}
    return data


def signals(m,h,calls,bank,rec):
    c = {k:np.array(v) for k,v in calls.items()}
    p = c['terrain_v4' if m=='ED' else 'hybrid2']
    xy = h[-1,:2]
    def spread(*a):
        v = np.array([b[:2] for b in a])
        return norm(v[:,None]-v).max()/p[2]
    peers = [c['terrain_v1'],c['terrain_v2']] if m=='ED' else [c['local']]
    dx,dy = xy-CENTER
    radius = norm(xy-CENTER)
    signals = dict(all='all',agreement='close' if spread(p,*peers)<=.25 else 'apart',
                   conflict='large' if spread(p,c['original'])>=1 else 'small',
                   region=('N' if dy<0 else 'S')+('W' if dx<0 else 'E'),
                   zone='inner' if radius<=1355/4 else 'outer',
                   density='dense' if (norm(bank-xy)<=h[-1,2]).sum()>=5 else 'sparse')
    if 'fieldGrid' in c:
        signals['trio']='close' if spread(p,*peers,c['fieldGrid'])<=.25 else 'apart'
        if signals['agreement']=='close':
            signals['gridCheck']=signals['trio']
    if len(h)>2 and rec is not None:
        signals['stability']='stable' if spread(p,rec)<=.25 else 'shifted'
    return p,c['original'],signals


def records(dev):
    calls = {(r['k'],r['id'],r['t']):{n:v[4:] for n,v in r['row'].items()}
             for r in json.loads((FOLDER/'results.json').read_bytes())}
    assert not set(calls)&set(dev)
    calls.update(dev)
    paths = {}
    for row in csv.DictReader((base/'spl-fixed-lock.csv').open()):
        f = OUT/'opening_paths_v1/select50/unified1'/('spl-fixed-'+row['map']+row['split']+'.npz')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
        with np.load(f) as z:
            assert (z['recursive']==50).all()
            paths.update({(row['map'],i):v for i,v in zip(z['ids'],z['p'][:,50])})
    data = list(inputs())
    rows = []
    for (m,s,t),(_,ids,p,_,_) in data:
        if s.startswith('S30'):
            continue
        bank = np.vstack([a[:,-2,:2] for (k,g,u),(_,_,a,_,_) in data
                          if m==k and u==t and g.startswith('S30')])
        for i,v in zip(ids,p):
            seq = paths.get((m,i))
            rec = seq[t-3] if seq is not None else None
            q,b,flags = signals(m,v[:-1],calls[m,i,t],bank,rec)
            if t==3 and rec is not None:
                assert norm(q-rec)<(1 if s=='hand' else .01)
            def score(q,y):
                a = metrics(q,y)
                return [a['overlap'],float(a['error']<=.5),float(a['overlap']>=.8)]
            y = v[-1]
            a = score(q,y)
            z = score(b,y)
            values = [*a,z[0],a[0]-z[0],float(a[0]>z[0]+1e-8),float(a[0]<z[0]-1e-8)]
            rows.append((m,s,'R'+str(t),flags,values))
            if t==5 and seq is not None:
                # Only flags made at R2 may describe opening-only chain performance.
                _,_,initial = signals(m,v[:2],calls[m,i,3],bank,seq[0])
                initial = {k:a for k,a in initial.items() if k in ('all','agreement','trio')}
                scores = np.array([score(d,y) for d,y in zip(seq,v[2:])])
                rows.append((m,s,'chain',initial,[scores[:,0].mean(),*scores[:,1:].min(0),*[np.nan]*4]))
    return rows


def report(rows):
    pairs = dict(agreement=['close','apart'],trio=['close','apart'],gridCheck=['close','apart'],density=['dense','sparse'],
                 stability=['stable','shifted'],zone=['inner','outer'],conflict=['large','small'])
    def fmt(v):
        return [round(x,6) if np.isfinite(x) else 'NA' for x in v]
    with (base/'model-agreement.csv').open('w',newline='') as f, (base/'agreement-contrasts.csv').open('w',newline='') as g:
        w,d = csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
        w.writerow('map split target signal group n iou half iou80 original gain wins losses'.split())
        d.writerow('map split target signal first second n1 n2 delta low high'.split())
        for k in ['All','WE','SP','ED']:
            for label,ss in splits.items():
                for target in ['R3','R4','R5','chain']:
                    groups = {}
                    for m,s,t,flags,v in rows:
                        if k not in ('All',m) or s not in ss or t!=target:
                            continue
                        for key,val in flags.items():
                            if key in ('trio','gridCheck') and label=='archive':
                                continue
                            groups.setdefault((key,val),[]).append(v)
                    for (key,val),vv in sorted(groups.items()):
                        a = np.array(vv)
                        w.writerow([k,label,target,key,val,len(a),*fmt(a.mean(0))])
                    for key,(first,second) in pairs.items():
                        if not all((key,v) in groups for v in (first,second)):
                            continue
                        a,b = [np.array(groups[key,v])[:,0] for v in (first,second)]
                        ci = [np.nan]*2
                        if min(len(a),len(b))>=10:
                            rng = np.random.default_rng(351)
                            ci = np.percentile(rng.choice(a,(3000,len(a))).mean(1)-
                                               rng.choice(b,(3000,len(b))).mean(1),[2.5,97.5])
                        d.writerow([k,label,target,key,first,second,len(a),len(b),*fmt([a.mean()-b.mean(),*ci])])


if __name__=='__main__':
    cache = Path('replay/agreement_dev_v1.json')
    dev = {(m,i,t):v for m,i,t,v in json.loads(cache.read_bytes())} if cache.exists() else development()
    assert len(dev)==177*3
    report(records(dev))
