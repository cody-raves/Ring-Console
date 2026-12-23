"""Test whether pulls follow gradients of a shared spatial potential."""
import numpy as np
from scipy.linalg import solve
from replay.recent_heading import norm, unit, score
if __package__:
    from .ellipse_probe import batches
else:
    from ellipse_probe import batches


def field(bank, p, t, width=65., coupling=0.):
    # Covariance of gradients of a scalar Gaussian random field.
    rounds = [t] if not coupling else [3, 4, 5]
    q = np.concatenate([bank[:, j-2, :2] for j in rounds])
    v = np.concatenate([unit(bank[:, j-1, :2]-bank[:, j-2, :2]) for j in rounds])
    tag = np.repeat(rounds, len(bank))

    def kernel(a, labels):
        d = (a[:, None]-q)/width
        w = np.exp(-.5*(d*d).sum(2))
        w *= np.where(labels[:, None] == tag, 1., coupling)
        block = (np.eye(2)-d[..., :, None]*d[..., None, :])*w[..., None, None]
        return block.transpose(0, 2, 1, 3).reshape(len(a)*2, -1)
    mat = kernel(q, tag)
    mat.flat[::len(mat)+1] += .35
    coef = solve(mat, v.ravel(), assume_a="pos")
    return (kernel(p, np.full(len(p), t))@coef).reshape(-1, 2)


def check(key, t, split):
    rows = []
    for bank, x, y, ref, _ in batches(key, t, split):
        p = x[:, 1, :2]
        v = ref[:, :2]-p
        calls = [ref]
        if t == 3:
            # Hindsight diagnostics only. Never inputs to field or forecasts.
            truth = y[:, :2]-p
            exact_length = np.c_[p+unit(v)*norm(truth)[:, None], ref[:, 2]]
            exact_heading = np.c_[p+unit(truth)*norm(v)[:, None], ref[:, 2]]
        for coupling in (0., .5):
            g = field(bank, p, t, coupling=coupling)
            for direction in (unit(v)+.6*g, g):
                call = np.c_[p + norm(v)[:, None]*unit(direction), ref[:, 2]]
                np.testing.assert_allclose(norm(call[:, :2]-p), norm(v), atol=1e-6)
                calls.append(call)
        if t == 3:
            calls.extend([exact_length, exact_heading])
        rows.append(np.column_stack([score(c, y) for c in calls]))
    return np.vstack(rows)


if __name__ == "__main__":
    splits = ("S30S1", "S30S2", "PL", "Playoffs", "S31S1", "S31S2", "gameplay")
    for t in (3, 4, 5):
        groups = {(k, s): check(k, t, s) for k in ("WE", "SP") for s in splits}
        for label, selection in (("mixed", splits[:6]), ("S31", splits[4:6]),
                                 ("hand", splits[6:])):
            for keys in (("WE",), ("SP",), ("WE", "SP")):
                a = np.vstack([groups[k, s] for k in keys for s in selection])
                delta = a[:, 1]-a[:, 0]
                boot = np.random.default_rng(381).choice(delta, (4000, len(a)))
                print(t, label, "/".join(keys), len(a),
                      " | ".join(f"{100*c.mean():.2f}/{sum(c>=.8)}/{sum(c<.3)}" for c in a.T),
                      "blend CI", np.percentile(100*boot.mean(1), [2.5, 97.5]).round(2))
