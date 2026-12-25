"""Run after roster_replay.py from the private project root."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from replay import sector_trial as s
from replay.evaluate import metrics

base=Path(__file__).parent
cache=s.OUT/'roster-switch-v1'
groups=['S31S1','S31S2','PL','Playoffs','hand']
cells=[(m,t) for m in ['WE','SP','ED'] for t in [3,4,5]]
def read(m,g,t):
    return json.loads((cache/f'{m}-{g}-{t}.json').read_bytes())
def perf(c,y):
    z=metrics(c,y)
    i=z['overlap']
    return [i,i*(1+(c[2]/y[2])**2)/(1+i),float(z['error']<=.5)]
def lock(rows):
    names=sorted(set.intersection(*(set(r['c']) for r in rows))-{'terrain_v3'})
    scores=np.array([[perf(r['c'][n],r['y'])[0] for n in names] for r in rows])
    avg=scores.mean(0)
    flags={}
    for k in sorted(set(sum([r['flags'] for r in rows],[]))):
        a=scores[[k in r['flags'] for r in rows]]
        flags[k]=((a.sum(0)-len(a)*avg)/(len(a)+20)).tolist()
    return dict(names=names,avg=avg.tolist(),flags=flags)
rules={m+str(t):lock(read(m,'S31S1',t)) for m,t in cells}
payload=json.dumps(rules,sort_keys=True,indent=1)
lockfile=base/'roster-lock.json'
if not lockfile.exists():lockfile.write_bytes(payload.encode())
assert lockfile.read_text()==payload
print('Lock',hashlib.sha256(payload.encode()).hexdigest(),flush=True)

def choose(m,t,c,flags):
    rule=rules[m+str(t)]
    eligible=[(i,n) for i,n in enumerate(rule['names']) if n in c]
    avg=np.array(rule['avg'])
    score=avg+np.mean([rule['flags'].get(k,np.zeros(len(avg))) for k in flags],0)
    best=lambda a:max(eligible,key=lambda p:round(a[p[0]],10))[1]
    return best(avg),best(score),[n for i,n in eligible]

def live():
    for p in Path('replay').glob('??-????????-blind.json'):
        m=p.name[:2]
        prev=p
        for t,suffix in enumerate(['R3-R4','R4-R5','R5-result'],3):
            nxt=p.with_name(p.name.replace('blind',suffix))
            if not nxt.exists():break
            z=json.loads(prev.read_bytes())
            q=json.loads(nxt.read_bytes())
            assert q['priorSHA']==hashlib.sha256(prev.read_bytes()).hexdigest()
            c=z[f'R{t}']
            assert all(q[f'R{t}scores'][n]['call']==v for n,v in c.items())
            a=s.scan(m,np.array(z['observed']),t)
            flags=[k if a[k] else 'not_'+k for k in ['tight','bent','pressure']]
            flags+=['outer' if s.norm(np.array(z['observed'][-1][:2])-s.CENTER)>1355/4 else 'inner']
            yield dict(m=m,id=p.name,t=t,g='live',c=c,y=q['observed'][-1],flags=flags)
            prev=nxt

rows=[r for m,t in cells for g in groups if not(m=='ED' and g in ['PL','Playoffs']) for r in read(m,g,t)]+list(live())
assert [sum(r['g']==g for r in rows) for g in groups+['live']]==[531,147,336,96,81,12]
assert len(rows)==len(set((r['m'],r['id'],r['t']) for r in rows))
saved={(r['k'],r['id'],r['t']):r['row'] for r in json.loads((s.FOLDER/'results.json').read_bytes())}
for r in rows:
    m,t,c=r['m'],r['t'],r['c']
    fixed,sel,pool=choose(m,t,c,r['flags'])
    main='hybrid2' if m!='ED' else 'terrain_v4' if 'terrain_v4' in c else 'terrain_v2'
    # Entire eligible roster: choose the circle with highest mean IoU
    # against distinct predictions; do not give copied calls extra votes.
    unique={tuple(np.round(v,5)):v for v in c.values()}
    consensus=max(sorted(c),key=lambda n:np.mean([metrics(c[n],v)['overlap'] for v in unique.values()]))
    scores={n:perf(v,r['y']) for n,v in c.items()}
    old=saved.get((m,r['id'],t),{})
    for n in old.keys()&c.keys():
        assert abs(scores[n][0]-old[n][0])<.0001,(m,t,n,r['id'],scores[n],old[n])
    key=lambda n:scores[n][0]
    r.update(scores=scores,main=main,fixed=fixed,sel=sel,pool=pool,consensus=consensus,
             top=max(pool,key=key),oracle=max(c,key=key))

rng=np.random.default_rng(5801)
def interval(sub,other):
    ids,idx=np.unique([r['id'] for r in sub],return_inverse=True)
    d=[r['scores'][r['sel']][0]-r['scores'][r[other]][0] for r in sub]
    sample=rng.integers(len(ids),size=(5000,len(ids)))
    boot=np.bincount(idx,weights=d)[sample].sum(1)/np.bincount(idx)[sample].sum(1)
    return np.round(100*np.percentile(boot,[2.5,97.5]),2)
def avg(v):return round(float(np.mean(v))*100,2)
summary=[]
models=[]
for label,parts in [(g,[g]) for g in groups+['live']]+[('ALGS',['PL','Playoffs']),('validation',['PL','Playoffs','S31S2'])]:
 for m in ['WE','SP','ED','all']:
  for t in [3,4,5,0]:
    sub=[r for r in rows if r['g'] in parts and m in ('all',r['m']) and t in (0,r['t'])]
    if not sub:continue
    info=dict(group=label,map=m,ring=t,n=len(sub))
    rec=info.copy()
    for k in ['main','fixed','sel','consensus','top','oracle']:
        z=[r['scores'][r[k]] for r in sub]
        rec[k]=avg([v[0] for v in z])
        rec[k+'Coverage']=avg([v[1] for v in z])
        rec[k+'Hits']=int(sum(v[2] for v in z))
        rec[k+'Best']=sum(v[0]>=r['scores'][r['oracle']][0]-1e-8 for r,v in zip(sub,z))
    for k in ['main','fixed']:
        rec[k+'Lo'],rec[k+'Hi']=interval(sub,k)
    rec['changes']=sum(r['fixed']!=r['sel'] for r in sub)
    summary.append(rec)
    if t and m!='all':
        for flag in ['all']+sorted(set(sum([r['flags'] for r in sub],[]))):
            a=[r for r in sub if flag=='all' or flag in r['flags']]
            for n in sorted(set.intersection(*(set(r['c']) for r in a))):
                z=[r['scores'][n] for r in a]
                best=[sum(abs(q[0]-v[0])<1e-8 for q in r['scores'].values()) if v[0]>=r['scores'][r['oracle']][0]-1e-8 else 0 for r,v in zip(a,z)]
                models.append(dict(group=label,map=m,ring=t,flag=flag,n=len(a),model=n,
                    selectable=n in a[0]['pool'],IoU=avg([v[0] for v in z]),coverage=avg([v[1] for v in z]),
                    hits=int(sum(v[2] for v in z)),bestShare=round(sum(1/b for b in best if b),4),
                    selected=sum(r['sel']==n for r in a),fixed=sum(r['fixed']==n for r in a)))
for name,data in [('summary',summary),('models',models)]:
 with (base/f'roster-{name}.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
    w.writeheader()
    w.writerows(data)
