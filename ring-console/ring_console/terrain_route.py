"""Offline bearing adjustment from terrain profiles along 36 candidate directions."""
import cv2
import numpy as np

from .direction_field import unit, norm

_ANGLES = np.arange(36) * (np.pi / 18)
_RAYS = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def layers(clearance, validity=None):
    fields = [np.minimum(clearance/40, 1)]
    if validity is not None:
        fields.append(np.clip(validity/40, -1, 1))
    return [cv2.boxFilter(f, -1, (s, s)) for f in fields for s in (15, 61)]


def _design(x, reach, maps):
    p = x[:, 1, :2]
    radial = unit(p-677.5) @ _RAYS.T
    distances = np.linspace(.25, 2.5, 10) * reach
    points = p[:, None, None] + _RAYS[None, :, None] * distances[:, None]
    i, j = np.clip(points.round().astype(int), 0, 1354).transpose(3, 0, 1, 2)
    features = np.concatenate([f[j, i] for f in maps], axis=2)
    controls = np.stack([radial, radial**2, radial*((norm(p-677.5)-300)/120),
                         unit(p-x[:, 0, :2]) @ _RAYS.T], axis=2)
    return features - features.mean(1, keepdims=True), controls


def _weights(logits):
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def fit(triples, maps, penalty):
    """Historical triples only. Control for radial position and incoming heading."""
    bank = np.asarray(triples, float)
    if (bank.ndim != 3 or bank.shape[1:] != (3, 3) or not len(bank)
            or not np.isfinite(bank).all() or not np.isfinite(penalty) or penalty <= 0
            or np.any(np.diff(bank[:, :, 2]) >= 0) or np.any(bank[:, 2, 2] <= 0)):
        raise ValueError("Expected shrinking training triples and a positive penalty")
    reach = np.median(bank[:, 1, 2] - bank[:, 2, 2])
    terrain, controls = _design(bank[:, :2], reach, maps)
    design = np.concatenate([terrain, controls], axis=2)
    target = _weights(18 * unit(bank[:, 2, :2]-bank[:, 1, :2]) @ _RAYS.T)
    coef = np.zeros(design.shape[2])
    ridge = penalty * len(bank) / 70
    for _ in range(16):
        prob = _weights(design @ coef)
        grad = np.einsum("ij,ijk->k", prob-target, design) + ridge*coef
        residual = design - (prob[:, None] @ design)
        weighted = (residual * np.sqrt(prob[..., None])).reshape(-1, len(coef))
        step = np.linalg.solve(weighted.T @ weighted + ridge*np.eye(len(coef)), grad)
        coef -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return reach, coef[:-4]


def rotate(pairs, calls, maps, model):
    """Keep the original length and radius. Add only the terrain contribution."""
    pairs = np.asarray(pairs, float)
    result = np.array(calls, float, copy=True)
    if (pairs.ndim != 3 or pairs.shape[1:] != (2, 3) or result.shape != (len(pairs), 3)
            or not np.isfinite(pairs).all() or not np.isfinite(result).all()):
        raise ValueError("Expected finite measured pairs and matching estimates")
    reach, coef = model
    terrain, _ = _design(pairs, reach, maps)
    p = pairs[:, 1, :2]
    delta = result[:, :2] - p
    vote = _weights(7 * unit(delta) @ _RAYS.T + terrain @ coef) @ _RAYS
    direction = np.where(norm(vote) > 1e-8, unit(vote), unit(delta))
    result[:, :2] = p + norm(delta) * direction
    return result
