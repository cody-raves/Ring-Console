"""From private replay root, use runpy.run_path on this file. No model fitting."""
from pathlib import Path
import hashlib,json
import numpy as np
from replay import sector_trial as s,season_priority,behavior,finish
from replay.bounded_geo import pair_call

base=Path(__file__).parent
cache=s.OUT/'roster-switch-v1'
cache.mkdir(exist_ok=True)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def group(m,g,t,ids,paths,bank):
    h=paths[:,:-1].copy()
    mask=s.terrain(m)
    orig=np.array([pair_call(m,t,u,1,1) for u in h])
    tri=s.triangle(h,bank,orig)
    room=h[:,-1,2]*(1-np.median(bank[:,t-1,2]/bank[:,t-2,2]))
    arrays=dict(original=orig,triangle=tri,mesh=s.mesh(h,bank,orig,t),
                GeoV1=s.rotate(t,h,orig,mask,room,'GeoV1')[0],
                soft=s.rotate(t,h,tri,mask,room,'R4-50' if m=='ED' else 'R3-50')[0])
    for j,u in enumerate(h):
        pair=[s.vision.RingCircle(i,*v) for i,v in enumerate(u[-2:],t-2)]
        calls={n:v[j] for n,v in arrays.items()}
        calls.update(s.picks(m,u,t))
        if m=='ED':
            r=s.forecast.district_predictions(pair,mask)
            calls.update(r['experimental'])
            calls['continue-pull']=r['circles']['continue-pull']
            calls.pop('r4_gap_v6',None)
            if g=='hand':
                for n in ['terrain_v3','r3_local_v5']:calls.pop(n,None)
            if g=='S31S1':
                for n in ['terrain_v4','r3_local_v5']:calls.pop(n,None)
        else:
            league=g in ('PL','Playoffs')
            calls.update(s.comparators(m,u,t,'transfer' if league else g))
            r=s.forecast.pair_predictions(s.forecast.MAPS[m],pair,terrain=mask)
            calls.update(r['experimental'])
            calls['anchor']=r['circles']['anchor']
            if league:
                extra=season_priority.forecasts(m,pair,calls['hybrid3' if t==5 else 'hybrid2'])[0]
                calls.update(extra)
                c=behavior.forecasts(m,pair,extra[season_priority.REFINED])[0]
                calls['behavior']=c
                calls.update({'back_'+k:v for k,v in finish.forecasts(m,pair,c)[0].items()})
        a=s.scan(m,u,t)
        flags=[k if a[k] else 'not_'+k for k in ['tight','bent','pressure']]
        flags+=['outer' if s.norm(u[-1,:2]-s.CENTER)>1355/4 else 'inner']
        assert np.isfinite(list(calls.values())).all()
        yield dict(m=m,t=t,g=g,id=ids[j],flags=flags,c={k:np.asarray(v,float).tolist() for k,v in calls.items()},y=paths[j,-1].tolist())

for dev in [True,False]:
    rows=[]
    for (m,g,t),(_,ids,paths,bank,_) in s.inputs():
        if g not in (['S31S1'] if dev else ['S31S2','PL','Playoffs','hand']):continue
        fp=cache/f'{m}-{g}-{t}.json'
        if not fp.exists():
            data=list(group(m,g,t,ids,paths,bank))
            with fp.open('x') as f:json.dump(data,f,allow_nan=False)
        print(fp.name,flush=True)
