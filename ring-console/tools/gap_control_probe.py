"""Match large gaps to tight controls; test a separate history-only adjustment."""
from replay import forward_data
import numpy as np
from replay.recent_heading import norm, unit, score
from scipy.optimize import linear_sum_assignment
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def match(b,t,width=80,angle=30,cut=.25):
    q,p,y=[b[:,i,:2] for i in range(t-3,t)]
    inc=p-q
    room=b[:,t-3,2]-b[:,t-2,2]
    gap=1-norm(inc)/room
    counter=(inc*(y-p)).sum(1)<0
    ok=(norm(inc)>3)&(norm(y-p)>3)
    i=np.flatnonzero((gap>=cut)&ok)
    j=np.flatnonzero((gap<=.03)&ok)
    d=norm(p[i,None]-p[j])
    theta=np.degrees(np.arccos(np.clip(unit(inc[i])@unit(inc[j]).T,-1,1)))
    cost=d/width+theta/angle
    cost[(d>width)|(theta>angle)]=1e5
    a,c=linear_sum_assignment(cost)
    keep=cost[a,c]<1e5
    a,c=a[keep],c[keep]
    return counter[i],counter[j],counter[i[a]],counter[j[c]],d[a,c],theta[a,c]


def shift(bank,x,z,t):
    p = x[:, 1, :2]
    inc = p-x[:, 0, :2]
    gap = 1-norm(inc)/(x[:, 0, 2]-x[:, 1, 2])
    center = bank[:, t-2, :2]
    past = center-bank[:, t-3, :2]
    tight = norm(past) >= .97*(bank[:, t-3, 2]-bank[:, t-2, 2])
    close = norm(p[:, None]-center)<=80
    aligned = unit(inc)@unit(past).T >= np.cos(np.radians(30))
    supported = (tight & close & aligned).any(1)
    reach = x[:, 1, 2:]-z[:, 2:]
    step = (z[:, :2]-p)/reach
    large = (gap>=.25) & (norm(inc)>3)
    for mask in (large, large & supported):
        move = step-.15*mask[:, None]*unit(inc)
        yield np.c_[p+reach*move/np.maximum(1.,norm(move)[:, None]),z[:, 2]]


def check(key, t, split):
    rows = []
    for bank, x, y, ref, flag in batches(key, t, split):
        options = [ref, *shift(bank, x, ref, t)]
        for c in options:
            assert np.all(norm(c[:, :2]-x[:, 1, :2])+c[:, 2]<=x[:, 1, 2]+1e-6)
            np.testing.assert_array_equal(c[:, 2], ref[:, 2])
        rows.append(np.column_stack([flag, *[score(c, y) for c in options]]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4, 5):
        for key in ("WE", "SP"):
            high, low, a, b, _, _ = match(forward_data.full(key)[0], t)
            print(key, t, "counter / total", [(int(u.sum()), len(u)) for u in (high, low, a, b)],
                  "discordant", (a & ~b).sum(), (b & ~a).sum())
            groups = {s: check(key, t, s)[:, 1:] for s in splits}
            for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]), ("hand", splits[6:])):
                z = np.vstack([groups[s] for s in selection])
                print(key, t, label, (100*z.mean(0)).round(3), (z>=.8).sum(0),
                      (z<.3).sum(0), (abs(z-z[:, :1])>1e-8).sum(0))
