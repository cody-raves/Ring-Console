"""Offline R1-locked seed diagnostic. Requires sibling entity_paths.py."""
import numpy as np
from scipy.spatial.distance import cdist
from entity_paths import ORIGIN, rot


def length(a):
    return np.linalg.norm(a, axis=-1)


def choose(openings, markers):
    # No R2–R5 input; indices refer to a fixed, sorted marker table.
    return cdist(openings, ORIGIN + .30*(markers[:, :2]-ORIGIN)).argmin(1)


def audit(path, markers, blocked):
    assert path.shape == (5, 3) and blocked.shape == (1355, 1355)
    # Rotate all five centers together, repeating R1 seed assignment each time.
    v = (path[:, :2]-ORIGIN) @ rot.transpose(0, 2, 1)
    q = ORIGIN + v
    idx = choose(q[:, 0], markers)
    e = markers[idx]
    axis = e[:, :2]-ORIGIN
    size = length(axis)
    assert size.min() > 0 and length(v[:, 0]).min() > 0
    along = (v*axis[:, None]).sum(-1)/size[:, None]
    cross = np.abs(v[:, :, 0]*axis[:, None, 1]-v[:, :, 1]*axis[:, None, 0])/size[:, None]
    angle = np.rad2deg(np.arctan2(cross, along))
    gap = length(v-axis[:, None])
    radial = v[:, 0]*size[:, None]/length(v[:, 0])[:, None]
    radial_gap = length(v-radial[:, None])
    closer = np.column_stack([np.zeros(len(v)), np.diff(gap, axis=1) < 0])
    metrics = np.stack([gap, gap[:, :1]-gap, along/size[:, None], cross, angle,
                        closer, gap <= path[:, 2], gap <= e[:, 2, None],
                        gap <= path[:, 2]+e[:, 2, None], radial_gap-gap], axis=2)
    # Same terrain profile as entity_paths; radial distances fixed by design.
    probes = np.vstack([np.zeros((1, 2)), rot[::10, :, 0]/2, rot[::10, :, 0]])
    pts = q[:, :, None] + path[None, :, None, 2:]*probes
    x, y = np.rint(pts).astype(int).transpose(3, 0, 1, 2)
    wall = ((x < 0) | (y < 0) | (x >= 1355) | (y >= 1355) |
            blocked[y.clip(0, 1354), x.clip(0, 1354)])
    prof = np.c_[wall[:, :, 0]*3., wall[:, :, 1:].mean(2)/.1]
    dist = ((prof[1:]-prof[0])**2).sum(1)
    keep = dist <= np.partition(dist, 35)[35]+1e-10
    return idx[0], np.stack([metrics[0], metrics[1:].mean(0), metrics[1:][keep].mean(0)])
