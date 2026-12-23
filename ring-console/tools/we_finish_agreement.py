"""Disjoint-history consensus: forecast only from the two visible rings."""
import numpy as np
from replay.recent_heading import norm, score
from replay import forward_data
if __package__:
    from . import we_finish_predict as fp, fresh_local as f
else:
    import we_finish_predict as fp, fresh_local as f


def consensus(bank, x, t, seed):
    order = np.random.default_rng(seed).permutation(len(bank))
    centers = np.stack([fp.region_first.region(bank[idx], x, t, 50)[0]
                        for idx in np.array_split(order, 3)], axis=1)
    spread = norm(centers - np.roll(centers, 1, axis=1)).max(1)
    return centers.mean(1), spread


def predict(bank, x, z, t, seed):
    end, spread = consensus(bank, x, t, seed)
    p = x[:, 1, :2]
    room = x[:, 1, 2:] - z[:, 2:]
    if t == 3:
        # Minimum change toward containing the predicted R5.
        v = z[:, :2]-end
        limit = z[:, 2:]-30.4
        target = end + v/np.maximum(1, norm(v)[:, None]/limit)
    elif t == 4:
        q = bank[:, 2, :2]
        line = bank[:, 4, :2]-q
        d = end-p
        aligned = np.einsum('bi,bij->bj', bank[:, 3, :2]-q, fp.basis(line))
        cost = (norm(q-p[:, None])/120)**2 + ((norm(line)-norm(d)[:, None])/15)**2
        w = np.exp(-.5*(cost-cost.min(1, keepdims=True)))
        target = p + np.einsum('nij,nj->ni', fp.basis(d), w@aligned/w.sum(1, keepdims=True))
    else:
        target = end
    step = target-p
    target = p+step/np.maximum(1, norm(step)[:, None]/room)
    alt = np.c_[.75*z[:, :2]+.25*target, z[:, 2]]
    assert np.all(norm(alt[:, :2]-p) <= room[:, 0]+1e-5)
    return end, spread <= .5*(x[:, 1, 2]-30.4), alt


def evaluate(t, s, seeds):
    rows = []
    paths, _, splits = forward_data.full('WE')
    cohort = paths[np.array(splits)==s]
    for bank, x, y, ref, _ in f.ladder.phase.batches('WE', t, s):
        if s == 'gameplay':
            a, _ = f.collect('WE', t)
            x, y = a[:, :2], a[:, 2]
            z = f.frame_shift.forecast('WE', t, x, s)
        else:
            z = list(f.ladder.phase.options(bank, x, ref, t))[f.ladder.INDEX['WE', t]]
        locked = [predict(bank, x, z, t, seed) for seed in seeds]
        centers, flags, calls = [np.stack(items) for items in zip(*locked)]
        selected = flags.sum(0)
        def average(values):
            return (values*flags[:, :, None]).sum(0)/np.maximum(1, selected[:, None])
        consensus_end = np.where(selected[:, None]>0, average(centers), centers.mean(0))
        # Compare the complementary cases without averaging inactive zeros.
        fallback = np.where(selected[:, None]>0, average(calls), z)
        if t == 3:
            locked.append((centers.mean(0), selected == 0, calls.mean(0)))
        locked.append((consensus_end, selected > len(seeds)//2, fallback))
        # Retrieve the later center only for diagnostics after calls are fixed.
        if s != 'gameplay':
            match = (cohort[None, :, t-3:t] == np.concatenate([x, y[:, None]], axis=1)[:, None]).all((2, 3))
            assert np.all(match.sum(1) == 1)
            truth = cohort[match.argmax(1), 4, :2]
        else:
            truth = np.full((len(x), 2), np.nan)
        old = score(z, y)
        rows.append(np.stack([np.c_[old, np.where(gate, score(alt, y), old),
                                   gate, norm(end-truth)] for end, gate, alt in locked]))
    return np.concatenate(rows, axis=1)


def run(t, seeds=(317, 318, 319, 320, 321)):
    hand = evaluate(t, 'gameplay', seeds)
    recent = np.concatenate([evaluate(t, s, seeds) for s in f.ladder.TEST[:2]], axis=1)
    mixed = np.concatenate([recent, *[evaluate(t, s, seeds) for s in ('S30S1', *f.ladder.phase.TRAIN)]], axis=1)
    for name, data in [('hand', hand), ('S31', recent), ('mixed', mixed)]:
        a = data[-1]
        mask = a[:, 2]>0
        delta = (data[:, :, 1]-data[:, :, 0]).mean(1)*100
        print(t, name, int(mask.sum()), [f.ladder.summary(c) for c in a[:, :2].T],
              'deltas', delta.round(3), 'median errors in/out',
              [round(float(np.median(a[m, 3])), 1) if m.any() else None for m in (mask, ~mask)], flush=True)


if __name__ == '__main__':
    for target in (3, 4, 5):
        run(target)
