"""Direct map-center to R1 versus R1 to R2 controls, without fitted angles."""
import numpy as np
from replay.recent_heading import norm, unit, score
if __package__:
    from . import alpha_we3 as alpha
else:
    import alpha_we3 as alpha


def compare(x, ref, y):
    a, p = x[:, 0, :2], x[:, 1, :2]
    move = ref[:, :2] - p
    out = [score(ref, y)]
    for ray in (a - 677.5, p - a):
        for direction in (ray, -ray, unit(move) + .25*unit(ray), unit(move) - .25*unit(ray)):
            v = np.where((norm(direction) > 1e-8)[:, None], unit(direction), unit(move))
            call = np.c_[p + norm(move)[:, None]*v, ref[:, 2]]
            out.append(score(call, y))
    return np.column_stack(out)


def evaluate(split):
    local = alpha.ss.ds.ct.fresh_local
    if split == 'gameplay':
        a, _ = local.collect('WE', 3)
        x = a[:, :2]
        return compare(x, local.frame_shift.forecast('WE', 3, x, split), a[:, 2])
    return np.vstack([compare(x, z, y) for _, x, y, z, _ in
                      local.ladder.phase.batches('WE', 3, split)])


if __name__ == '__main__':
    hand = evaluate('gameplay')
    s31 = np.vstack([evaluate(s) for s in ('S31S1', 'S31S2')])
    older = np.vstack([evaluate(s) for s in ('S30S1', 'S30S2', 'PL', 'Playoffs')])
    for label, a in [('hand', hand), ('S31', s31), ('mixed', np.vstack([older, s31]))]:
        print(label, len(a), (100*a.mean(0)).round(3), (a>=.8).sum(0), (a<.3).sum(0))
