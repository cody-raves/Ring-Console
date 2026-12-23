"""Paired sensitivity check on the frozen WE R5 guarded correction."""
import numpy as np
if __package__:
    from . import charlie_joint as c, frame_shift
else:
    import charlie_joint as c, frame_shift


def test(s, rng, n=16):
    bank, x, y, ref = next(c.batches(s))
    pairs = np.tile(x, (n+1, 1, 1))
    pairs[len(x):] += rng.normal(size=pairs[len(x):].shape)*[2, 2, 1]
    z = frame_shift.forecast('WE', 5, pairs, s)
    np.testing.assert_allclose(z[:len(x)], ref)
    alt = dict(c.predictions(bank, pairs, z))[100., 1., .25]
    truth = np.tile(y, (n+1, 1))
    return np.stack([c.score(call, truth).reshape(n+1, -1) for call in (z, alt)], axis=2)


if __name__ == '__main__':
    rng = np.random.default_rng(167)
    a, b, hand = [test(s, rng) for s in c.ladder.TEST]
    for label, scores in [('hand', hand), ('S31', np.concatenate([a, b], axis=1))]:
        d = scores[0, :, 1] - scores[0, :, 0]
        draws = rng.choice(d, size=(5000, len(d))).mean(1)
        noisy = scores[1:]
        bad = (noisy < .3).sum(1)
        print(label, 'paired interval pp', np.percentile(100*draws, [2.5, 97.5]),
              'noisy means', noisy.mean((0, 1))*100, 'severe avg', bad.mean(0),
              'fewer/same/more', np.unique(np.sign(bad[:, 1]-bad[:, 0]), return_counts=True),
              'hits avg', (noisy >= .8).sum(1).mean(0))
