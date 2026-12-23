"""Compare similar versus opposing incoming directions at matched R2 distances."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from replay import forward_data, transfer_field
from replay.recent_heading import norm, unit


def compare(bank,x,y,control):
    p = x[:,1,:2]
    q = bank[:,1,:2]
    distance = norm(p[:,None]-q)
    alignment = unit(p-x[:,0,:2])@unit(q-bank[:,0,:2]).T
    history = (bank[:,2,:2]-q)/(bank[:,1,2:]-bank[:,2,2:])
    truth = (y[:,:2]-p)/(x[:,1,2:]-y[:,2:])
    rows = []
    for i,d in enumerate(distance):
        a, = np.where((d<=100)&(alignment[i]>=np.cos(np.pi/4)))
        b, = np.where((d<=100)&(alignment[i]<control))
        cost = abs(d[a,None]-d[b])
        left,right = linear_sum_assignment(np.where(cost<=5,cost,1e5))
        keep = cost[left,right]<=5
        if keep.any():
            def stats(ids):
                return [d[ids].mean(),norm(history[ids]-truth[i]).mean(),
                        (unit(history[ids])@unit(truth[i])).mean()]
            rows.append(stats(a[left[keep]])+stats(b[right[keep]]))
    return np.asarray(rows).reshape(-1,6)


def main(control):
    for k in ("WE","SP"):
        groups = []
        for s in ("S30S1","S30S2","PL","Playoffs","S31S1","S31S2"):
            if s=="S30S1":
                bank = forward_data.cases(k,"S30S2",3)[0]
                a = np.vstack([compare(np.delete(bank,i,axis=0),r[None,:2],r[None,2],control)
                               for i,r in enumerate(bank)])
            else:
                bank,x,y,_ = forward_data.cases(k,s,3)
                if s.startswith("S31"):
                    bank = np.vstack(transfer_field.banks(k,s))
                a = compare(bank,x,y,control)
            groups.append(a)
        for name,group in (("mixed",groups),("S31",groups[-2:])):
            a = np.vstack(group)
            delta = a[:,1]-a[:,4]
            print(k,name,len(a),a.mean(0).round(4),
                  np.percentile(np.random.default_rng(404).choice(delta,(5000,len(a))).mean(1),
                                [2.5,97.5]).round(4))


if __name__=="__main__":
    main(0.)
    main(np.cos(np.pi/4))
