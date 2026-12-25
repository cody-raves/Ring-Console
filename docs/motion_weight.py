"""Path-level class probabilities, using sibling opening_budget.py."""
import numpy as np
from itertools import product
import opening_budget as b


def probabilities(reference, openings, candidates):
    """Shapes: (n,5,3), (m,2,3), (m,50,3,3). Last dim = x,y,r."""
    paths = np.concatenate([np.repeat(openings[:, None], 50, axis=1),
                            candidates], axis=2).reshape(-1, 5, 3)
    schedule = np.median(reference[:, :, 2], axis=0)
    weights = []
    for t in (2, 3, 4):
        x, f, _ = b.features(reference[:, :t], schedule)
        z, u, room = b.features(paths[:, :t], schedule)
        back, enter = b.labels(reference[:, :t+1])
        prob_back = b.estimate(x[-1], back, z[-1])
        use = back & (f >= 0)
        prob_cross = (np.ones(len(paths)) if t == 2 else
                      b.estimate(x[-1][use], enter[use], z[-1]))
        prob_cross[(u < 0) | (u > room+3)] = 0
        p = np.stack([1-prob_back, prob_back*(1-prob_cross),
                      prob_back*prob_cross], axis=1)
        assert np.allclose(p.sum(1), 1) and p.min() >= 0
        backward, crossing = b.labels(paths[:, :t+1])
        cls = backward.astype(int)+crossing.astype(int)
        weights.append(p[np.arange(len(paths)), cls])
    return np.stack(weights, axis=1).reshape(-1, 50, 3)


def picks(scores, prob, weights):
    scale = np.maximum(scores.std(1, keepdims=True), 1e-9)
    logits = (scores-scores.mean(1, keepdims=True))/scale
    return (logits+np.log(prob.clip(.01, 1))@weights).argmax(1)


def tune(scores, prob, hit, iou):
    i = np.arange(len(scores))
    def objective(w):
        j = picks(scores, prob, w)
        return hit[i, j].sum(), iou[i, j].mean(), -sum(w)
    return max(product([0., .125, .5, 1.], repeat=3), key=objective)
