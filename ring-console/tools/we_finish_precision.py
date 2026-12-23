"""Post-reveal sensitivity only: how precise would an R5 estimate have to be?"""
import numpy as np
from replay import forward_data
from replay.recent_heading import norm, score
if __package__:
    from . import profile_ladder as ladder
else:
    import profile_ladder as ladder


def project(x, z, finish):
    # Closest predicted child that can contain the proposed R5, when feasible.
    p = x[:, 1, :2]
    reach = x[:, 1, 2:] - finish[:, 2:]
    anchor = p + (finish[:, :2]-p)/np.maximum(1, norm(finish[:, :2]-p)[:, None]/reach)
    offset = z[:, :2]-anchor
    budget = z[:, 2:]-finish[:, 2:]
    center = anchor + offset*np.minimum(1, budget/np.maximum(norm(offset)[:, None], 1e-8))
    delta = center-p
    room = x[:, 1, 2:]-z[:, 2:]
    return np.c_[p+delta/np.maximum(1, norm(delta)[:, None]/room), z[:, 2]]


def run(t, s):
    paths, _, splits = forward_data.full('WE')
    test = paths[np.array(splits)==s]
    rows = []
    for b, x, y, ref, _ in ladder.phase.batches('WE', t, s):
        z = list(ladder.phase.options(b, x, ref, t))[ladder.INDEX['WE', t]]
        # Align after locking the baseline. No forecast claims from this point on.
        for pair, target, call in zip(x, y, z, strict=True):
            match = np.all(test[:, t-3:t] == np.vstack([pair, target]), axis=(1, 2))
            assert match.sum() == 1
            rows.append((pair, target, call, test[match][0, 4], b))
    assert len(rows)==len(test)
    x, y, z, end, banks = map(np.array, zip(*rows))
    end[:, 2] = 30.4
    out = [score(z, y)]
    for error in (0, 15, 30, 60, 90):
        probes = []
        for angle in np.arange(16)*np.pi/8:
            guess = end + error*np.array([np.cos(angle), np.sin(angle), 0])
            probes.append(score(project(x, z, guess), y))
        out.append(np.mean(probes, axis=0))
    # Learn from prior paths in coordinates aligned toward their R5 center.
    def basis(delta):
        axis = delta/np.maximum(norm(delta)[:, None], 1e-6)
        return np.stack([axis, axis[:, ::-1]*[-1, 1]], axis=2)

    hist = banks[:, :, t-2, :2]
    line = banks[:, :, 4, :2]-hist
    frames = basis(line.reshape(-1, 2)).reshape(*line.shape[:2], 2, 2)
    moves = banks[:, :, t-1, :2]-hist
    aligned = np.einsum('nbi,nbij->nbj', moves, frames)
    p = x[:, 1, :2]
    for error in (0, 15, 30, 60, 90):
        probes = []
        for angle in np.arange(16)*np.pi/8:
            d = end[:, :2]-p + error*np.array([np.cos(angle), np.sin(angle)])
            weights = np.exp(-.5*((norm(hist-p[:, None])/120)**2 +
                                    ((norm(line)-norm(d)[:, None])/15)**2))
            v = (aligned*weights[:, :, None]).sum(1)/np.maximum(weights.sum(1, keepdims=True), 1e-8)
            step = np.einsum('nij,nj->ni', basis(d), v)
            pred = np.c_[p+step/np.maximum(1, norm(step)[:, None]/(x[:, 1, 2:]-z[:, 2:])), z[:, 2]]
            probes.append(score(pred, y))
        out.append(np.mean(probes, axis=0))
    return np.column_stack(out)


if __name__ == '__main__':
    for t in (3, 4):
        s31 = np.vstack([run(t, s) for s in ladder.TEST[:2]])
        mixed = np.vstack([s31, *[run(t, s) for s in ('S30S1', *ladder.phase.TRAIN)]])
        for group in (s31, mixed):
            print(t, len(group), (100*group.mean(0)).round(2), flush=True)
