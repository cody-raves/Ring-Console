"""R3: distinguish backward pulls from choosing the wrong lateral side."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def frame(x):
    p = x[:, 1, :2]
    v = p-x[:, 0, :2]
    axis = unit(v)
    side = np.c_[-axis[:, 1], axis[:, 0]]
    travel = norm(v)/(x[:, 0, 2]-x[:, 1, 2])
    return p, axis, side, travel


def challenge(bank, x, z, lateral):
    # A reflection changes just one sign, not radius or distance.
    p, axis, side, travel = frame(x)
    q, u, transverse, amount = frame(bank)
    normal = side if lateral else axis
    component = ((z[:, :2]-p)*normal).sum(1)
    mirror = z.copy()
    mirror[:, :2] -= 2*component[:, None]*normal
    np.testing.assert_allclose(norm(mirror[:, :2]-p), norm(z[:, :2]-p), atol=1e-6)
    past = bank[:, 2, :2]-q
    # In query coordinates, match nearby moves with comparable absolute
    # projection. No future query geometry or outcome is used.
    base = (norm(p[:, None]-q)/85)**2
    base += ((travel[:, None]-amount)/.25)**2
    base += (norm(axis[:, None]-u)/.9)**2
    past_axis = transverse if lateral else u
    proj = (unit(past)*past_axis).sum(1)
    value = component/np.maximum(norm(z[:, :2]-p), 1e-8)
    base += ((abs(value[:, None])-abs(proj))/.4)**2
    w = np.exp(-.5*base)*(norm(past)>3)*(amount>.02)
    vote = (w@np.sign(proj))/(1+w.sum(1))
    flip = (vote*np.sign(value)<-.35)&(travel>.02)
    return mirror, flip, normal


def evaluate(k, s):
    rows = []
    for bank, x, y, z, _ in ladder.phase.batches(k, 3, s):
        old = score(z, y)
        cols = [old]
        both = z.copy()
        best = old.copy()
        for lateral in (False, True):
            mirror, flip, normal = challenge(bank, x, z, lateral)
            new = score(mirror, y)
            best = np.maximum(best, new)
            both[flip, :2] += mirror[flip, :2]-z[flip, :2]
            actual = ((y[:, :2]-x[:, 1, :2])*normal).sum(1)
            cols.extend([np.where(flip, new, old), np.maximum(old, new),
                         flip, actual<0, new>old+1e-8])
        reverse = z.copy()
        reverse[:, :2] = 2*x[:, 1, :2]-z[:, :2]
        np.testing.assert_allclose(norm(both[:, :2]-x[:, 1, :2]),
                                   norm(z[:, :2]-x[:, 1, :2]), atol=1e-6)
        cols.extend([score(both, y), np.maximum(best, score(reverse, y))])
        # Hindsight only: rotate toward the actual ray, stopping at the cap.
        p = x[:, 1, :2]
        v, truth = z[:, :2]-p, y[:, :2]-p
        angle = np.arccos(np.clip((unit(v)*unit(truth)).sum(1), -1, 1))
        for cap in (20, 30):
            residual = np.maximum(0, angle-np.deg2rad(cap))[:, None]
            ray = unit(truth)
            rotated = ray*np.cos(residual)+ray[:, ::-1]*[-1, 1]*np.sin(residual)
            rotated = np.where((norm(truth)>0)[:, None], rotated, unit(v))
            cols.append(score(np.c_[p+norm(v)[:, None]*rotated, z[:, 2]], y))
        rows.extend(np.column_stack(cols))
    return np.vstack(rows)


def report(name, a):
    print(name, ladder.summary(a[:, 0]))
    print("both", ladder.summary(a[:, -4]), "best of four", ladder.summary(a[:, -3]))
    print("post-reveal caps 20/30", (100*a[:, -2:].mean(0)).round(3))
    for i in (1, 6):
        call, best, flip, neg, wrong = a[:, i:i+5].T
        print("side" if i==6 else "pull", ladder.summary(call),
              "oracle", round(100*best.mean(), 3),
              "n flips, useful, negative, wrong, severe fixed",
              [int(v.sum()) for v in (flip, flip*wrong, neg, wrong, (a[:, 0]<.3)&(best>=.3))])


if __name__ == "__main__":
    for k in ladder.phase.MAPS:
        dev = np.vstack([evaluate(k, s) for s in ladder.phase.TRAIN])
        first, second, hand = [evaluate(k, s) for s in ladder.TEST]
        archive = np.vstack([evaluate(k, "S30S1"), dev, first, second])
        report(k+" mixed", archive)
        report(k+" S31", np.vstack([first, second]))
        report(k+" hand", hand)
