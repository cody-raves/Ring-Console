"""Run with Python and NumPy. No private replay or fitting needed."""
import csv
from pathlib import Path
import numpy as np

base = Path(__file__).parent
splits = {'dev':['S31S1'], 'public':['S31S2'], 'PL':['PL'],
          'Playoffs':['Playoffs'], 'ALGS':['PL','Playoffs']}


def summarize(rows, field, rng):
    ids = sorted({r['game'] for r in rows})
    games = {k:i for i,k in enumerate(ids)}
    ix = np.array([games[r['game']] for r in rows])
    low = np.array([r[field]=='low' for r in rows])
    p,q,e,h = np.array([[float(r[k]) for k in
                        ['primary','pull','error_primary','error_pull']] for r in rows]).T
    delta = q-p
    both = (e>.5)&(h>.5)
    def avg(x,mask):
        return x[mask].mean()*100 if mask.any() else np.nan
    def ci(mask):
        count = np.bincount(ix,weights=mask,minlength=len(ids))
        if (count>0).sum()<10:
            return [np.nan,np.nan]
        total = np.bincount(ix,weights=delta*low,minlength=len(ids))
        # Resample whole games, including non-low calls at zero gain for policy.
        draw = rng.integers(len(ids),size=(4000,len(ids)))
        denom = count[draw].sum(1)
        valid = denom>0
        return np.percentile(100*total[draw].sum(1)[valid]/denom[valid],[2.5,97.5])
    all_rows = np.ones(len(rows),bool)
    return [len(ids),len(rows),len(set(ix[low])),sum(low),avg(p,low),avg(q,low),
            avg(delta,low),*ci(low),avg(delta>1e-8,low),avg(e<=.5,low),avg(h<=.5,low),
            avg(both,low),avg(both,~low),avg(p,~low),avg(q,~low),avg(delta,~low),
            avg(p,all_rows),avg(np.where(low,q,p),all_rows),avg(delta*low,all_rows),*ci(all_rows)]


def run():
    with (base/'low-pull-input.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data)==len({(r['game'],r['ring']) for r in data})==1110
    assert len({r['game'] for r in data})==len({(r['game'],r['map'],r['split']) for r in data})==370
    with (base/'confidence-four.csv').open() as f:
        reference = {(r['map'],r['split'],r['ring'],r['mode'],r['tier']):r for r in csv.DictReader(f)}
    rng = np.random.default_rng(481)
    with (base/'low-pull.csv').open('w',newline='') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow(('split mode map ring games calls low_games low_calls primary_low pull_low '
                    'pull_gain_low lo95 hi95 pull_wins_low primary_half_low pull_half_low '
                    'both_miss_low both_miss_rest primary_rest pull_rest pull_gain_rest '
                    'primary_all policy_all policy_gain policy_lo95 policy_hi95').split())
        for split,groups in splits.items():
            for mode in (['trio','agreement'] if 'S31' not in groups[0] else ['agreement']):
                field = 'tier' if mode=='trio' else 'agreement'
                for m in ['All','WE','SP','ED']:
                    for ring in ['all','R3','R4','R5']:
                        rows = [r for r in data if r['split'] in groups and m in ('All',r['map'])
                                and ring in ('all',r['ring'])]
                        if not rows:
                            continue
                        if ring!='all':
                            for tier in ['low','medium','high']:
                                subset = [r for r in rows if r[field]==tier]
                                ref = reference.get((m,split,ring,mode,tier))
                                assert len(subset)==(int(ref['n']) if ref else 0)
                                if subset:
                                    assert abs(np.mean([float(r['primary']) for r in subset])-float(ref['iou']))<1e-6
                        values = summarize(rows,field,rng)
                        w.writerow([split,mode,m,ring,*[round(v,2) if np.isfinite(v) else 'NA' for v in values]])


if __name__=='__main__':
    run()
