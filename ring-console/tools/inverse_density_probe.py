"""Private R3 replay. Evaluate a child density times a reverse R2 movement model."""
import numpy as np
from scipy.spatial.distance import cdist

from replay import combined_field, side_rank, transfer_check, transfer_field
from replay.recent_heading import norm, score
if __package__:
    from . import outward_probe
else:
    import outward_probe


def grid():
    # Uniform area cells, plus the parent itself and the exact contact rim.
    u = np.arange(-16, 17) / 16
    disk = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    theta = np.arange(96) * np.pi / 48
    return np.vstack((disk[norm(disk) < 1], np.c_[np.cos(theta), np.sin(theta)]))


def median(points, mass):
    mass = mass / mass.sum()
    center = mass @ points
    for _ in range(15):
        w = mass / np.maximum(norm(points-center), .01)
        center = (w @ points) / w.sum()
    return center


def predict(bank, pairs, calls):
    child = bank[:, 2, :2]
    back = (bank[:, 1, :2]-child)/(bank[:, 1, 2:]-bank[:, 2, 2:])
    offset = grid()
    # Given a hypothetical R3, how likely is the normalized step back to R2?
    likelihood = np.exp(-.5*cdist(-offset, back, "sqeuclidean")/.32**2)
    outputs = [calls.copy() for _ in range(3)]
    for i, (pair, call) in enumerate(zip(pairs, calls, strict=True)):
        parent = pair[1, :2]
        room = pair[1, 2]-call[2]
        points = parent + room*offset
        nearby = np.exp(-.5*cdist(points, child, "sqeuclidean")/65**2)
        density = nearby.sum(1)
        conditional = (nearby*likelihood).sum(1)/np.maximum(density, 1e-20)
        joint = density*conditional
        anchor = np.exp(-.5*(norm(points-call[:2])/(.35*room))**2)
        for out, mass in zip(outputs, (joint, anchor*conditional, anchor*joint), strict=True):
            out[i, :2] = median(points, mass)
    # Separate angular evidence from the median's tendency to shorten travel.
    p = pairs[:, 1, :2]
    direction = outputs[-1][:, :2]-p
    length = norm(direction)
    rotated = calls.copy()
    valid = length > 1e-8
    ratio = norm(calls[valid, :2]-p[valid])/length[valid]
    rotated[valid, :2] = p[valid] + direction[valid]*ratio[:, None]
    outputs.append(rotated)
    for out in outputs:
        if not np.all(norm(out[:, :2]-pairs[:, 1, :2])+out[:, 2] <= pairs[:, 1, 2]+1e-6):
            raise ValueError("Invalid R3 candidate")
    return outputs


def check(key, split):
    rows = transfer_check.inputs(key, 3, split)
    x = np.array([pair for _, pair, _ in rows], float)
    bank = np.vstack(transfer_field.banks(key, split))
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
    z = outward_probe.extend(bank, x, outward_probe.adjust(key, bank, x, z))
    variants = predict(bank, x, z)
    y = np.array([answer for _, _, answer in rows], float)
    return np.column_stack([score(o, y) for o in [z, *variants]])


if __name__ == "__main__":
    print("Outward | joint | anchored reverse only | anchored joint | anchored joint heading only")
    for label, splits in (("S31", ("S31S1", "S31S2")), ("gameplay", ("gameplay",))):
        groups = []
        for key in ("WE", "SP", "both"):
            if key != "both":
                groups.append(np.vstack([check(key, split) for split in splits]))
            a = np.vstack(groups) if key == "both" else groups[-1]
            print(label, key, len(a), (100*a.mean(0)).round(3),
                  "hits", (a >= .8).sum(0), "severe", (a < .3).sum(0), flush=True)
