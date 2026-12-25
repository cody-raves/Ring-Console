"""Offline end-location audit. Inputs in 1355-map pixels; no game access."""
import numpy as np
from scipy.spatial.distance import cdist

ORIGIN = np.array([677.5, 677.5])
theta = np.deg2rad(np.arange(360))
rot = np.array([[np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)]]).transpose(2, 0, 1)


def audit(path, markers, blocked):
    """path: 5 x (x,y,r); markers: n x (x,y,r); blocked: boolean grid."""
    assert path.shape == (5, 3) and blocked.shape == (1355, 1355)
    parent = ORIGIN
    outputs = []
    costs = []
    profiles = []

    def profile(q, radius):
        # Match normalized radial position, local open fraction and center type.
        rays = rot[::10, :, 0]
        sample = q[:, None] + np.vstack([rays * radius * f for f in (.5, 1)])
        pts = np.concatenate([q[:, None], sample], 1)
        x, y = np.rint(pts).astype(int).transpose(2, 0, 1)
        wall = ((x < 0) | (x >= 1355) | (y < 0) | (y >= 1355) |
                blocked[y.clip(0, 1354), x.clip(0, 1354)])
        return np.c_[np.linalg.norm(q-ORIGIN, axis=1)/100,
                     wall[:, 1:].mean(1)/.1, wall[:, 0]*3.]

    def summarize(values, prof):
        dist = np.sum((prof-prof[0])**2, axis=1)
        # Include all ties at the 36th closest nonzero rotation.
        keep = dist[1:] <= np.partition(dist[1:], 35)[35]+1e-10
        return np.stack([values[0], values.mean(0), values[1:][keep].mean(0)])

    for x, y, radius in path:
        point = np.array([x, y])
        q = parent + rot @ (point-parent)
        q[0] = point
        d = cdist(q, markers[:, :2])
        gap = np.maximum(0, d-markers[:, 2])
        values = np.c_[gap.min(1), (d <= radius).sum(1),
                       (gap <= radius).any(1), (gap == 0).any(1)]
        outputs.append(summarize(values, profile(q, radius)))
        # Rotate the entire path as a rigid object around map center.
        z = ORIGIN + rot @ (point-ORIGIN)
        z[0] = point
        costs.append(np.maximum(0, cdist(z, markers[:, :2])-markers[:, 2])/radius)
        profiles.append(profile(z, radius))
        parent = point
    costs = np.stack(costs)
    chain = np.c_[costs.mean(0).min(1), (costs.max(0) <= 1).any(1)]
    return np.stack(outputs), summarize(chain, np.hstack(profiles))
