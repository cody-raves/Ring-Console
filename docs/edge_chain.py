"""From private replay root: runpy.run_path(path_to_script, run_name='__main__')."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact


def wilson(k,n):
    p=k/n
    z=1.959964
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (p+z*z/(2*n)+np.array([-h,h]))/(1+z*z/n)


def compare(a,b):
    counts=[len(a),int(a.sum()),len(b),int(b.sum())]
    if not len(a)*len(b):
        return counts+['NA']*4
    x,y=a.mean(),b.mean()
    lo,hi=wilson(a.sum(),len(a))
    l,h=wilson(b.sum(),len(b))
    p=fisher_exact([[a.sum(),len(a)-a.sum()],[b.sum(),len(b)-b.sum()]])[1]
    return counts+[float(f'{v:.7g}') for v in
                   (x-y,x-y-np.hypot(x-lo,h-y),x-y+np.hypot(hi-x,y-l),p)]


def run(inputs):
    groups={}
    seen=set()
    for (m,s,t),(_,ids,p,_,_) in inputs:
        if t!=5:
            continue
        assert p.shape==(len(ids),5,3) and np.isfinite(p).all()
        for i in ids:
            assert (m,i) not in seen
            seen.add((m,i))
        groups[m,s]=p
    sets={s:[s] for m,s in sorted(groups)}
    sets.update(Public30=['S30S1','S30S2'],ALGS=['PL','Playoffs'],
                archive=['PL','Playoffs','S31S2'])
    with Path(__file__).with_name('edge-chain.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('split map target threshold event edge_n edge_hits other_n other_hits delta low high fisher_p'.split())
        for label,ss in sets.items():
            for key in ['All','WE','SP','ED']:
                rows=[p for (m,s),p in groups.items() if s in ss and key in (m,'All')]
                if not rows:
                    continue
                p=np.concatenate(rows)
                d=np.diff(p[:,:,:2],axis=1)
                room=-np.diff(p[:,:,2],axis=1)
                length=np.linalg.norm(d,axis=2)
                assert (room>0).all() and (length>0).all()
                travel=length/room
                for i in range(1,4):
                    cosine=(d[:,i-1]*d[:,i]).sum(1)/(length[:,i-1]*length[:,i])
                    turn=cosine<np.cos(np.pi/4)
                    for q in [.9,.85,.95]:
                        prev=travel[:,i-1]>=q
                        edge=travel[:,i]>=q
                        for event,v in [('edgeTurn',edge&turn),('edge',edge),
                                        ('turnGivenEdge',turn),('edgeReverse',edge&(cosine<0))]:
                            mask=edge if event=='turnGivenEdge' else np.ones_like(edge)
                            stats=compare(v[prev&mask],v[~prev&mask])
                            w.writerow([label,key,'R'+str(i+2),q,event,*stats])


if __name__=='__main__':
    from replay.bounded_geo import inputs
    run(inputs())
