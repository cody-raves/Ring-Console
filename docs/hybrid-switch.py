"""Run from private replay root: python -m ... via runpy.run_path."""
import csv
import json
from pathlib import Path
import numpy as np
from replay import r5_direction as d, sector_trial as trial
from replay.evaluate import metrics

base = Path(__file__).parent
rules = ['never','always','small','large','near','far','aligned','other','tight','wide','joint']
def features(m,h):
    calls = trial.comparators(m,h,5,'dev')
    a = np.array(calls['hybrid2'])
    pair = [trial.vision.RingCircle(i,*v) for i,v in enumerate(h[-2:],3)]
    b,info = d.predict(m,pair,a)
    assert np.allclose(b,calls['hybrid3'])
    p = h[-1,:2]
    assert abs(np.linalg.norm(a[:2]-p)-np.linalg.norm(b[:2]-p)) < 1e-6
    if info['rule']!='rotate':
        return a,b,{'same'}
    starts = (d.sp_local if m=='SP' else d.we_local).BANK[:,2,:2]
    o = (p-starts)/d.WIDTH
    w = np.exp(-.5*(o*o).sum(1))
    fan = .5*w@o/(w.sum()+.05)
    hy = d.hybrid
    room = h[-1,2]-a[2]
    x,y = np.rint(p+1.5*room*hy.UNIT).astype(int).T
    _,_,c,v = hy.layers(m)
    terrain = -.15*hy.unit(c[y,x]@hy.UNIT)+.075*hy.unit(v[y,x]@hy.UNIT)
    normal = (a[:2]-p)[::-1]*[-1,1]
    aligned = (normal@fan)*(normal@terrain)>0
    near = info['nearest_px']<=30
    wide = info['gap_inner']>.4
    tags = {'always','small' if abs(info['rotation_deg'])<=15 else 'large',
            'near' if near else 'far','aligned' if aligned else 'other',
            'wide' if wide else 'tight'}
    if near and aligned and wide:
        tags.add('joint')
    return a,b,tags

def replay(groups):
    rows=[]
    for (m,s,t),(_,ids,paths,_,_) in trial.inputs():
        if t!=5 or m not in ('SP','WE') or s not in groups:
            continue
        for i,h in zip(ids,paths):
            a,b,tags=features(m,h[:-1])
            def score(q):
                z=metrics(q,h[-1])
                return [z['overlap'],float(z['error']<=.5)]
            rows.append((m,s,i,tags,np.array([score(a),score(b)])))
    return rows

def pick(rows):
    choices={}
    for m in ['WE','SP']:
        sub=[r for r in rows if r[0]==m]
        def gain(k):
            delta=[z[1,0]-z[0,0] for _,_,_,tags,z in sub if k in tags]
            return sum(delta) if len(delta)>=10 or k=='never' else -np.inf
        choices[m]=max(rules,key=gain)
    return choices

dev=replay(['S31S1'])
locked=pick(dev)
print('Locked',locked,flush=True)
val=replay(['S31S2','PL','Playoffs'])
assert len({(m,i) for m,s,i,_,_ in dev+val})==len(dev+val)
rng=np.random.default_rng(541)
def ci(x):
    return np.percentile(x[rng.integers(len(x),size=(10000,len(x)))].mean(1),[2.5,97.5])*100

out=[]
for group,splits in [('dev',['S31S1']),('Public',['S31S2']),('PL',['PL']),('Playoffs',['Playoffs']),
                     ('ALGS',['PL','Playoffs']),('validation',['PL','Playoffs','S31S2'])]:
    for m in ['SP','WE','both']:
        data=[r for r in dev+val if r[1] in splits and m in ('both',r[0])]
        for k in ['all','same',*rules[1:]]:
            sub=[r for r in data if k=='all' or k in r[3]]
            if not sub: continue
            z=np.stack([r[4] for r in sub])
            a,b=z[:,0],z[:,1]
            use=np.array([locked[r[0]] in r[3] for r in sub])
            q=z[np.arange(len(sub)),use.astype(int)]
            diff=b[:,0]-a[:,0]
            win=(diff>1e-8).sum()
            loss=(diff< -1e-8).sum()
            right=((use & (diff>1e-8))|(~use & (diff< -1e-8))).sum()
            fields=dict(group=group,map=m,subset=k,n=len(sub),wins=win,losses=loss,ties=len(sub)-win-loss,
                        chose3=use.sum(),right=right)
            for code,v in [('H2',a),('H3',b),('switch',q)]:
                fields[code]=round(100*v[:,0].mean(),3)
                fields[code+'Hits']=int(v[:,1].sum())
            fields['oracle']=round(100*np.maximum(a[:,0],b[:,0]).mean(),3)
            for name,delta in [('H3vs2',diff),('vs2',q[:,0]-a[:,0]),('vs3',q[:,0]-b[:,0])]:
                fields[name],fields[name+'Lo'],fields[name+'Hi']=np.round([100*delta.mean(),*ci(delta)],3)
            out.append(fields)
with (base/'hybrid-switch.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(out)
