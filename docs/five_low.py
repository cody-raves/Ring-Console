"""Frozen lookup rules, paired whole-game evaluation. Run from docs with NumPy."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

base = Path(__file__).parent
features = 'direction distance reversal terrain dispersion'.split()
names = ['primary','center','pull']
rings = ['R3','R4','R5']
lock = base/'five-low-lock.json'


def rules(dev):
    assert all(r['split']=='S31S1' and r['tier']=='low' for r in dev)
    def choose(group):
        if len(group)<10:
            return 'primary'
        means = [np.mean([float(r[n]) for r in group]) for n in names]
        return names[int(np.argmax(means))]
    table = {}
    for t in rings:
        g = [r for r in dev if r['ring']==t]
        table[t] = {'ring':choose(g)}
        for f in features:
            table[t][f] = {v:choose([r for r in g if r[f]==v]) for v in '01'}
    return table


def picks(table,t,flags):
    row = table[t]
    votes = [row[f][v] for f,v in zip(features,flags)]
    joint = next((n for n in names if votes.count(n)>=3),'primary')
    return [row['ring'],*votes,joint]


def report(data,table):
    rng = np.random.default_rng(915)
    with (base/'five-low.csv').open('w',newline='') as a,(base/'five-low-types.csv').open('w',newline='') as b:
        w,z = [csv.writer(f,lineterminator='\n') for f in (a,b)]
        w.writerow(('split map ring games n primary center pull oracle ring_only '+ ' '.join(features)+
                    ' vote vote_minus_primary lo95 hi95 vote_minus_ring choose_primary choose_center choose_pull best_ties_ok').split())
        z.writerow('split map ring flag present n primary center pull oracle all_under_30 reversed_pct'.split())
        for split,ss in dict(dev=['S31S1'],public=['S31S2'],PL=['PL'],Playoffs=['Playoffs'],ALGS=['PL','Playoffs']).items():
            for m in ['All','WE','SP','ED']:
                for t in ['All',*rings]:
                    g = [r for r in data if r['split'] in ss and m in ('All',r['map']) and t in ('All',r['ring'])]
                    if not g:
                        continue
                    chosen = np.array([[names.index(n) for n in picks(table,r['ring'],[r[f] for f in features])] for r in g])
                    scores = np.array([[float(r[n]) for n in names] for r in g])*100
                    oracle = scores.max(1)
                    outcomes = scores[np.arange(len(g))[:,None],chosen]
                    diff = outcomes[:,-1]-scores[:,0]
                    games,ix = np.unique([r['game'] for r in g],return_inverse=True)
                    ci = ['NA','NA']
                    if len(games)>=10 and np.any(chosen[:,-1]!=0):
                        draw = rng.integers(len(games),size=(4000,len(games)))
                        boot = np.bincount(ix,weights=diff)[draw].sum(1)/np.bincount(ix)[draw].sum(1)
                        ci = np.percentile(boot,[2.5,97.5]).round(2)
                    key = [split,m,t]
                    w.writerow([*key,len(games),len(g),*scores.mean(0).round(2),round(oracle.mean(),2),
                                *outcomes.mean(0).round(2),round(diff.mean(),2),*ci,
                                round((outcomes[:,-1]-outcomes[:,0]).mean(),2),
                                *np.bincount(chosen[:,-1],minlength=3),sum(outcomes[:,-1]>=oracle-1e-8)])
                    for f in features:
                        for v in '01':
                            mask = np.array([r[f]==v for r in g])
                            if mask.any():
                                z.writerow([*key,f,v,sum(mask),*scores[mask].mean(0).round(2),
                                            round(oracle[mask].mean(),2),round(100*(oracle[mask]<30).mean(),2),
                                            round(100*np.mean([int(r['reversed']) for r in g if r[f]==v]),2)])


if __name__=='__main__':
    with (base/'five-low-input.csv').open() as f:
        data = [r for r in csv.DictReader(f) if r['tier']=='low']
    dev = [r for r in data if r['split']=='S31S1']
    assert len(dev)==194
    spec = dict(dev_hash=hashlib.sha256(json.dumps(dev).encode()).hexdigest(),table=rules(dev))
    if '--lock' in sys.argv:
        with lock.open('x') as f:
            json.dump(spec,f,indent=2)
            f.write('\n')
    else:
        frozen = json.loads(lock.read_bytes())
        assert spec==frozen
        assert len(data)==512 and len({(r['game'],r['ring']) for r in data})==512
        report(data,frozen['table'])
