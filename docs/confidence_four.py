"""Frozen confidence overlay. No outcome or future circle needed to call indicator()."""
import csv
import json
from pathlib import Path
import numpy as np
from model_agreement import records, development, splits, base, signals


def indicator(flags, mode='auto'):
    if mode=='auto':
        mode = 'trio' if 'trio' in flags else 'agreement'
    close = flags[mode]=='close'
    conflict = flags['conflict']=='large'
    outside = flags['zone']=='outer'
    stable = flags.get('stability')
    points = 2*close + outside + (stable=='stable') - conflict
    return dict(mode=mode, close=close, large_conflict=conflict, outer=outside,
                stability=stable, points=points,
                tier='high' if points>=3 else 'medium' if points==2 else 'low')


def lock_case(path):
    import hashlib, datetime
    data = json.loads(path.read_bytes())
    h = np.array(data['observed'])
    _,_,flags = signals(data['map'],h,data['R3'],np.empty((0,2)),None)
    result = indicator(flags)
    result.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  lock=hashlib.sha256(path.read_bytes()).hexdigest(),target='R3')
    with path.with_name(path.stem+'-confidence.json').open('x') as f:
        json.dump(result,f,indent=2)
    print(result)


def auc(points,hit):
    a,b = points[hit],points[~hit]
    if not len(a)*len(b):
        return np.nan
    d = a[:,None]-b
    return (d>0).mean()+.5*(d==0).mean()


def test():
    cache = Path('replay/agreement_dev_v1.json')
    dev = {(m,i,t):v for m,i,t,v in json.loads(cache.read_bytes())} if cache.exists() else development()
    rows = records(dev)
    def fmt(*a):
        return [round(x,6) if np.isfinite(x) else 'NA' for x in a]
    with (base/'confidence-four.csv').open('w',newline='') as f, (base/'confidence-check.csv').open('w',newline='') as g:
        w,z = csv.writer(f,lineterminator='\n'),csv.writer(g,lineterminator='\n')
        w.writerow('map split ring mode tier n iou half_hits half_rate iou80_rate'.split())
        z.writerow('map split ring mode n auc_points auc_close n_high high_minus_rest low95 high95'.split())
        for m in ['All','WE','SP','ED']:
            for name,ss in splits.items():
                for t in ('R3','R4','R5'):
                    for mode in ('agreement','trio'):
                        if mode=='trio' and name=='archive':
                            continue
                        sub = [(indicator(flags,mode),v) for k,s,r,flags,v in rows
                               if m in ('All',k) and s in ss and r==t and mode in flags
                               and (t=='R3' or 'stability' in flags)]
                        if not sub:
                            continue
                        if name=='archive' and m=='All':
                            assert len(sub)==193
                        vals = np.array([v[:3] for _,v in sub])
                        pts = np.array([x['points'] for x,_ in sub])
                        close = np.array([int(x['close']) for x,_ in sub])
                        hit = vals[:,1]>0
                        for tier in ('all','low','medium','high'):
                            a = vals[[tier=='all' or x['tier']==tier for x,_ in sub]]
                            if len(a):
                                w.writerow([m,name,t,mode,tier,len(a),round(a[:,0].mean(),6),
                                            int(a[:,1].sum()),*fmt(*a[:,1:].mean(0))])
                        high = pts>=3
                        a,b = vals[high,0],vals[~high,0]
                        ci = [np.nan]*2
                        if min(len(a),len(b))>=10:
                            rng=np.random.default_rng(652)
                            ci=np.percentile(rng.choice(a,(4000,len(a))).mean(1)-
                                             rng.choice(b,(4000,len(b))).mean(1),[2.5,97.5])
                        diff = a.mean()-b.mean() if len(a)*len(b) else np.nan
                        z.writerow([m,name,t,mode,len(sub),*fmt(auc(pts,hit),auc(close,hit)),
                                    len(a),*fmt(diff,*ci)])


if __name__=='__main__':
    test()
