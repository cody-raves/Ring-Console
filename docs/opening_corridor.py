"""R1-R2 axis diagnostics on a 1355 grid; requires entity_paths.py."""
import numpy as np
from entity_paths import rot, ORIGIN


def audit(path, blocked):
    start = path[1, :2]
    axis = start-path[0, :2]
    length = np.linalg.norm(axis)
    assert length > 0
    axis /= length
    side = np.array([-axis[1], axis[0]])
    v = (path[2:, :2]-start) @ rot.transpose(0, 2, 1)
    q = start+v
    f, s = v@axis, v@side
    steps = np.diff(v, axis=1, prepend=np.zeros((360, 1, 2)))
    back = steps@axis < -1e-8
    behind = f < -1e-8
    cross = behind & ~np.c_[np.zeros(360, bool), behind[:, :-1]]
    line = np.abs(s) <= np.abs(f)/np.sqrt(3)+1e-9
    width = np.abs(s) <= path[2:, 2]
    toward = s*np.sign((ORIGIN-start)@side) > 1e-8
    metrics = np.stack([np.abs(s), f, line, line & (f > 0), line & behind,
                        back, behind, cross, width, toward], axis=2)
    joint = np.stack([line.all(1), (line & (f > 0)).all(1),
                      width.all(1), back.any(1), behind.any(1)], axis=1)
    probes = np.vstack([np.zeros((1, 2)), rot[::10, :, 0]/2, rot[::10, :, 0]])
    pts = q[:, :, None] + path[None, 2:, None, 2:]*probes
    x, y = np.rint(pts).astype(int).transpose(3, 0, 1, 2)
    wall = ((x < 0) | (y < 0) | (x >= 1355) | (y >= 1355) |
            blocked[y.clip(0, 1354), x.clip(0, 1354)])
    prof = np.c_[np.linalg.norm(q-ORIGIN, axis=2)/100,
                 wall[:, :, 0]*3., wall[:, :, 1:].mean(2)/.1]
    dist = ((prof[1:]-prof[0])**2).sum(1)
    keep = dist <= np.partition(dist, 35)[35]+1e-10

    def summary(z):
        return np.stack([z[0], z.mean(0), z[1:][keep].mean(0)])

    assert np.allclose(f[0]**2+s[0]**2, ((path[2:, :2]-start)**2).sum(1))
    return summary(metrics), summary(joint)
