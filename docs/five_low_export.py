"""Private snapshot adapter. Use the previous frozen low-pull cohort and scores."""
import csv, json
from itertools import combinations
from math import dist
from pathlib import Path
import numpy as np
from model_agreement import inputs,FOLDER,base
from replay.sector_trial import masks
from blind_baselines import continuation,iou


def features(m,h,c):
    keys = ('terrain_v4','terrain_v1','terrain_v2','terrain_v3') if m=='ED' else ('hybrid2','local','app','hybrid1')
    a = np.array([c[k][:2] for k in keys])-h[-1,:2]
    r = c[keys[0]][2]
    lengths = np.linalg.norm(a,axis=1)
    angles = [np.degrees(np.arccos(np.clip(x@y/(u*v),-1,1)))
              for (x,u),(y,v) in combinations(zip(a,lengths),2) if min(u,v)>=.15*r]
    turn = max(angles,default=0)
    spread = np.median([dist(x,y) for x,y in combinations(a,2)])/r
    edges = [dist(x[:2],y[:2])>=.9*(x[2]-y[2]) for x,y in zip(h,h[1:])]
    # Count separated viable alternatives on a fixed 16-bearing sweep.
    blocked,invalid = masks(m)
    t = np.arange(16)*np.pi/8
    rays = np.column_stack((np.cos(t),np.sin(t)))
    centers = h[-1,:2]+.85*(h[-1,2]-r)*rays
    samples = np.vstack(([0,0],.5*r*rays,.9*r*rays))
    x,y = np.rint(centers[:,None,:]+samples).astype(int).transpose(2,0,1)
    inside = (x>=0)&(x<1355)&(y>=0)&(y<1355)
    x,y = x.clip(0,1354),y.clip(0,1354)
    ok = inside & ~blocked[y,x] & ~invalid[y,x]
    rate = ok.mean(axis=1)
    viable = ok[:,0] & (rate>=.65) & (rate>=rate.max()-.1)
    ambiguous = any(4<=j-i<=12 for i,j in combinations(np.flatnonzero(viable),2)) and not viable.all()
    return [int(b) for b in (turn>=90, bool(angles) and turn<=45 and np.ptp(lengths)>=.3*r,
            len(edges)>=2 and all(edges[-2:]), ambiguous, spread>=.5)]


def run():
    calls = {(m,i,t):v for m,i,t,v in json.loads(Path('replay/agreement_dev_v1.json').read_bytes())}
    calls.update({(r['k'],r['id'],r['t']):{n:v[4:] for n,v in r['row'].items()}
                  for r in json.loads((FOLDER/'results.json').read_bytes())})
    with (base/'low-pull-input.csv').open() as f:
        old = iter(csv.DictReader(f))
        rows = []
        ids = {}
        for (m,s,t),(_,names,paths,_,_) in inputs():
            if s.startswith('S30') or s=='hand':
                continue
            for name,path in zip(names,paths):
                row = next(old)
                idx = ids.setdefault((m,name),len(ids)+1)
                assert (str(idx),m,s,'R'+str(t))==tuple(row[k] for k in ('game','map','split','ring'))
                c = calls[m,name,t]
                h = path[:-1]
                flags = features(m,h,c)
                primary = c['terrain_v4' if m=='ED' else 'hybrid2']
                x,y,r = h[-1]
                prev = h[-2]
                u,v,w = continuation((prev[0]-x,prev[1]-y,prev[2]),r,primary[2])
                actual = path[-1]
                scores = [iou(q,actual) for q in (primary,(x,y,w),(x+u,y+v,w))]
                assert np.allclose(scores[::2],[float(row['primary']),float(row['pull'])])
                reverse = (h[-1,:2]-h[-2,:2])@(actual[:2]-h[-1,:2])<0
                rows.append([idx,m,s,'R'+str(t),row['tier'],*flags,*scores,int(reverse)])
        assert next(old,None) is None and len(rows)==1110
    with (base/'five-low-input.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('game map split ring tier direction distance reversal terrain dispersion primary center pull reversed'.split())
        w.writerows(rows)


if __name__=='__main__':
    run()
