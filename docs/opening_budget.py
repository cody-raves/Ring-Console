"""One-step counter-pull tests. Coordinates on 1355 map grid."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-9, norm(x)[:, None])


def dot(a, b):
    return np.sum(a*b, axis=-1)


def features(h, schedule):
    # h stops at the last visible ring; schedule from development only.
    t = h.shape[1]
    cur = h[:, -1, :2]
    radial = (cur-677.5)/400
    last = cur-h[:, -2, :2]
    axis = h[:, 1, :2]-h[:, 0, :2]
    assert np.all(norm(axis) > 0)
    u = unit(axis)
    offset = cur-h[:, 1, :2]
    f = dot(offset, u)
    room = h[:, -1, 2]-schedule[t]
    total = h[:, -1, 2]-schedule[4]
    assert np.all(room > 0)
    local = np.c_[radial, norm(radial)]
    if t > 2:
        local = np.c_[local, unit(last), norm(last), dot(unit(last), unit(radial))]
    direction = np.c_[local, u, dot(u, unit(radial))]
    if t > 2:
        direction = np.c_[direction, dot(u, unit(last))]
    length = np.c_[direction, norm(axis), norm(axis)/(h[:, 0, 2]-h[:, 1, 2])]
    budget = np.c_[length, f/room, np.abs(f)/total, norm(offset)/total,
                   (room-f)/norm(axis), total/norm(axis)]
    return [local, direction, length, budget], f, room


def labels(path):
    u = unit(path[:, 1, :2]-path[:, 0, :2])
    f = dot(path[:, -2, :2]-path[:, 1, :2], u)
    end = dot(path[:, -1, :2]-path[:, 1, :2], u)
    back = end < f-1e-8
    enter = (f >= 0) & (end < -1e-8)
    assert np.all(~enter | back)
    return back, enter


def estimate(x, y, test):
    # Fixed ridge penalty. Unpenalized intercept, no class balancing.
    center = x.mean(0)
    scale = np.maximum(x.std(0), .0001)
    def transform(a):
        return np.c_[np.ones(len(a)), ((a-center)/scale).clip(-4, 4)]
    a = transform(x)
    if len(np.unique(y)) < 2:
        return np.full(len(test), (y.sum()+.5)/(len(y)+1))
    def loss(w):
        z = a@w
        penalty = np.r_[0., w[1:]]
        return (np.logaddexp(0, z)-y*z).sum()+5*(w@penalty), a.T@(expit(z)-y)+10*penalty
    fit = minimize(loss, np.zeros(a.shape[1]), jac=True, method='L-BFGS-B')
    assert fit.success
    return expit(transform(test)@fit.x)
