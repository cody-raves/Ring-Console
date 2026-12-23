"""Compare R3 grids under identical synthetic R2 measurement errors."""
import numpy as np
if __package__:
    from . import compact_resolution as cr
else:
    import compact_resolution as cr

c = cr.compact
REPEATS = 32


def replay(s, rng, repeats):
    rows = []
    for public, x, y in c.gap_travel_check.cases("SP", 3, s):
        bank = np.vstack(c.transfer_field.banks("SP", s)) if s in c.ladder.TEST else public
        q = np.tile(x, (1+repeats, 1, 1))
        q[len(x):, 1] += rng.normal(size=(len(x)*repeats, 3))*[2,2,1]
        shifted = np.tile(q, (5,1,1))
        shifted[:,1,:2] += np.repeat([[0,0],[3,0],[-3,0],[0,3],[0,-3]], len(q), axis=0)
        fine = cr.lookup("SP", bank, shifted, 128)[0].reshape(5, len(q), 3)
        coarse = cr.lookup("SP", bank, q, 64)[0]
        # A local average of four neighboring predictions plus the central one.
        smooth = fine.mean(0)
        baseline = c.grid_learning_curve.estimate("SP", 3, public, q)
        calls = [coarse, fine[0], smooth, baseline]
        for z in calls:
            assert np.all(c.norm(z[:,:2]-q[:,1,:2])+z[:,2]<=q[:,1,2]+1e-6)
        actual = np.tile(y, (1+repeats,1))
        a = np.column_stack([c.score(z, actual) for z in calls])
        rows.append(a.reshape(1+repeats, len(x), len(calls)))
    return np.concatenate(rows, axis=1)


def report(name, data):
    a = data[0]
    print(name, *[c.ladder.summary(v) for v in a.T])
    for i in range(1, a.shape[1]):
        delta = (a[:, i]-a[:, 0])*100
        rng = np.random.default_rng(803)
        sample = rng.choice(delta, size=(5000,len(delta))).mean(1)
        if len(delta)>=10:
            print("median / mean excluding largest three gains / trimmed mean",
                  np.round([np.median(delta), np.sort(delta)[:-3].mean(),
                            np.sort(delta)[3:-3].mean()],3))
        print(i, "wins losses", sum(delta>1e-7), sum(delta<-1e-7),
              "hit gain/loss", sum((a[:,i]>=.8)&(a[:,0]<.8)), sum((a[:,i]<.8)&(a[:,0]>=.8)),
              "delta/95% interval", np.round([delta.mean(), *np.percentile(sample,[2.5,97.5])],3))
        if len(data)>1:
            d = (data[1:,:,i]-data[1:,:,0]).mean(1)*100
            print("noise wins / mean / min / max", sum(d>0), np.round([d.mean(),d.min(),d.max()],3))


if __name__ == "__main__":
    rng = np.random.default_rng(2041)
    a,b,h = [replay(s, rng, REPEATS) for s in c.ladder.TEST]
    s31 = np.concatenate([a,b],axis=1)
    for name,group in zip(("split1","split2","S31","hand"), (a,b,s31,h)):
        report(name,group[:,:,:3])
        report(name+" public vs 64",group[:,:,[3,0]])
    earlier = [replay(s,rng,0) for s in ("S30S1", *c.ladder.phase.TRAIN)]
    for name, group in [("forward public", np.concatenate([earlier[1],s31[:1]],axis=1)),
                        ("mixed", np.concatenate([*earlier,s31[:1]],axis=1))]:
        report(name,group[:,:,:3])
        report(name+" public vs 64",group[:,:,[3,0]])
