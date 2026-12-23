"""Offline R3 experiment. Supply prior-only history, measured pairs and reference calls."""
import numpy as np
from scipy.optimize import minimize


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(1e-8, norm(v)[..., None])


def cosine(a, b):
    return np.sum(unit(a)*unit(b), axis=-1)


def design(x, bank):
    p, q, dest = x[:, 1, :2], bank[:, 1, :2], bank[:, 2, :2]
    candidate, historic = dest - p[:, None], dest - q
    room = x[:, 1, 2:] - np.median(bank[:, 2, 2])
    if np.any(room <= 0):
        raise ValueError("Parent too small for the training R3 radius")
    travel = norm(candidate)/room
    step = norm(historic)/(bank[:, 1, 2] - bank[:, 2, 2])
    radial = cosine(candidate, p[:, None]-677.5)
    edge = (norm(p-677.5)[:, None]-300)/125
    incoming = cosine(candidate, (p-x[:, 0, :2])[:, None])
    alignment = cosine(candidate, historic)
    distance = norm(p[:, None]-q)/room
    terms = [travel, travel**2, radial, edge*radial, incoming, alignment,
             distance, abs(step-travel), alignment*radial]
    for width in (.05, .2, .6):
        terms.extend([np.exp(-.5*((travel-1)/width)**2),
                      np.exp(-.5*((travel-step)/width)**2),
                      np.exp(-.5*(distance/width)**2), np.exp((alignment-1)/width)])
    return np.stack(terms, -1), -.5*(np.maximum(0, travel-1)/.1)**2


def fit(bank):
    features, prior = design(bank[:, :2], bank)
    distance = norm(bank[:, None, 2, :2] - bank[:, 2, :2])
    np.fill_diagonal(prior, -np.inf)
    labels = np.exp(-.5*(distance/15)**2 + prior)
    labels /= .25 + labels.sum(1, keepdims=True)

    def loss(coef):
        logits = features @ coef + prior
        weights = np.exp(logits-logits.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        residual = weights*labels.sum(1, keepdims=True) - labels
        return (-np.sum(labels*np.log(weights+1e-30)) + coef@coef,
                np.einsum("ij,ijk->k", residual, features) + 2*coef)

    result = minimize(loss, np.zeros(features.shape[2]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def predict(history, pairs, calls):
    """Rotate only with at least two reachable destinations; preserve radius and travel."""
    bank = np.asarray(history, float)[:, :3]
    x = np.asarray(pairs, float)
    z = np.array(calls, float, copy=True)
    if (len(bank) < 2 or bank.shape[1:] != (3, 3) or x.shape != (len(z), 2, 3)
            or z.shape[1:] != (3,) or np.any(np.diff(bank[:, :, 2]) >= 0)
            or not all(np.isfinite(a).all() for a in (bank, x, z))):
        raise ValueError("Expected finite R1–R3 history, pairs and matching forecasts")
    p = x[:, 1, :2]
    v = z[:, :2]-p
    options = bank[:, 2, :2]-p[:, None]
    room = x[:, 1, 2:] - z[:, 2:]
    active = (norm(options) <= room).sum(1) >= 2
    if not active.any():
        return z
    features, prior = design(x[active], bank)
    logits = features @ fit(bank) + prior
    gap = norm(options[active]-v[active, None])
    weights = np.exp(logits-logits.max(1, keepdims=True)-.5*(gap/20)**2)
    vote = (weights[..., None]*options[active]).sum(1)/(.25+weights.sum(1, keepdims=True))
    direction = unit(v[active]+vote)
    revised = p[active] + direction*norm(v[active])[:, None]
    z[active, :2] = np.where(norm(direction)[:, None] > .99, revised, z[active, :2])
    return z
