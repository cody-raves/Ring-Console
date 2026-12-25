"""Directional terrain tests. Paths: N x 5 x (x,y,r); mask true = blocked."""
import numpy as np
import contact_test as ct

names = ['slide', 'reflect', 'opening', 'shape']


def signals(paths, field):
    point, _, tight, _, _ = ct.measure(paths, field)
    mask = field[..., 0]
    result = np.zeros((*tight.shape, 4, 3))
    i, t = np.where(tight)
    theta = np.arange(32)*np.pi/16
    directions = np.stack([np.cos(theta), np.sin(theta)], 1)
    for start in range(0, len(i), 2000):
        j, k = i[start:start+2000], t[start:start+2000]
        p = point[j, k]
        u = paths[j, k+1, :2]-paths[j, k, :2]
        v = paths[j, k+2, :2]-paths[j, k+1, :2]
        u = u/np.linalg.norm(u, axis=1)[:, None]
        speed = np.linalg.norm(v, axis=1)
        v = v/np.maximum(speed[:, None], 1e-9)
        side = u[:, ::-1]*[-1, 1]
        rays = u[:, None]*directions[None, :, :1]+side[:, None]*directions[None, :, 1:]
        xy = p[:, None, None]+rays[:, :, None]*np.arange(10, 61, 10)[None, None, :, None]
        x, y = np.rint(xy).astype(int).transpose(3, 0, 1, 2)
        free = (mask[y.clip(0,1354), x.clip(0,1354)] < .5) & (x>=0) & (y>=0) & (x<1355) & (y<1355)
        share = free.mean(2)
        normal = (rays*share[..., None]).mean(1)
        length = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(length[:, None], 1e-9)
        dot = lambda a, b: (a*b).sum(1)
        incidence = dot(u, normal)
        reflected = u-2*incidence[:, None]*normal
        # Nearest angular corridor; average ties rather than preferring left.
        corridor = share >= 5/6
        cost = np.where(corridor, np.minimum(np.arange(32), 32-np.arange(32)), 99)
        nearest = corridor & (cost == cost.min(1)[:, None])
        opening = (nearest[..., None]*rays).sum(1)/nearest.sum(1).clip(1)[:, None]
        mixed = (share.min(1)<1) & (share.max(1)>0) & (speed>0)
        active = np.stack([length>=.05, (length>=.05)&(incidence<0),
                           ~corridor[:, 0]&corridor.any(1), np.ptp(share, axis=1)>0], 1) & mixed[:, None]
        def evaluate(w):
            sector = np.rint(np.arctan2(dot(w,side),dot(w,u))*16/np.pi).astype(int)%32
            return np.stack([1-2*dot(w,normal)**2, dot(w,reflected), dot(w,opening),
                             share[np.arange(len(w)), sector]-share.mean(1)], 1)*active
        mirror = 2*dot(v,u)[:, None]*u-v
        result[j,k] = np.stack([evaluate(v), evaluate(mirror), active], 2)
    return result


def scores(openings, candidates, field):
    paths = np.concatenate([np.repeat(openings[:, None], 50, axis=1),
                            candidates], 2).reshape(-1, 5, 3)
    return signals(paths, field)[..., 0].reshape(-1, 50, 3, 4)
