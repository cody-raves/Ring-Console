"""Optional export from the private frozen replay snapshot; no model execution."""
import csv
import json
from pathlib import Path
from math import dist
from model_agreement import records, inputs, FOLDER, base
from confidence_four import indicator
from blind_baselines import continuation, iou


def export():
    dev = {(m,i,t):v for m,i,t,v in json.loads(Path('replay/agreement_dev_v1.json').read_bytes())}
    assert len(dev) == 531
    flags = iter(row for row in records(dev) if row[2] != 'chain')
    calls = {(r['k'],r['id'],r['t']):{n:v[4:] for n,v in r['row'].items()}
             for r in json.loads((FOLDER/'results.json').read_bytes())}
    calls.update(dev)
    ids = {}
    rows = []
    for (m,s,t),(_,names,paths,_,_) in inputs():
        if s.startswith('S30'):
            continue
        for name,path in zip(names,paths):
            k,g,ring,f,values = next(flags)
            assert (k,g,ring) == (m,s,'R'+str(t))
            if s == 'hand':
                continue
            assert t == 3 or 'stability' in f
            idx = ids.setdefault((m,name),len(ids)+1)
            mode = 'trio' if s in ('PL','Playoffs') else 'agreement'
            tier = indicator(f,mode)['tier']
            common = indicator(f,'agreement')['tier']
            primary = calls[m,name,t]['terrain_v4' if m=='ED' else 'hybrid2']
            prev,parent = path[-3:-1]
            x,y,r = continuation((prev[0]-parent[0],prev[1]-parent[1],prev[2]),parent[2],primary[2])
            pull = (parent[0]+x,parent[1]+y,r)
            actual = path[-1]
            scores = [iou(q,actual) for q in (primary,pull)]
            errors = [dist(q[:2],actual[:2])/actual[2] for q in (primary,pull)]
            assert abs(scores[0]-values[0]) < 1e-5 and (errors[0]<=.5)==values[1]
            rows.append([idx,m,s,ring,tier,common,*scores,*errors])
    assert next(flags,None) is None and len(ids)==370 and len(rows)==1110
    with (base/'low-pull-input.csv').open('w',newline='') as fp:
        w = csv.writer(fp,lineterminator='\n')
        w.writerow('game map split ring tier agreement primary pull error_primary error_pull'.split())
        w.writerows(rows)


if __name__ == '__main__':
    export()
