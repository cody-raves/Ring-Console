"""Run by path from the private project root using system Python with SciPy."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
from replay import combined_field, destination_probe, hybrid, outward, side_rank, transfer_check, transfer_field
from replay.recent_heading import norm, report, score, unit


def frame(x):
    heading = unit(x[:, 1, :2] - x[:, 0, :2])
    return np.stack((heading, outward.perpendicular(heading)), axis=1)


def features(key, x, bank, train=False):
    p = x[:, 1, :2]
    basis = frame(x)
    gap = 1 - norm(p-x[:, 0, :2])/(x[:, 0, 2]-x[:, 1, 2])
    values = [gap, np.exp(-np.maximum(0, gap)/.03), norm(p-677.5)/400,
              np.einsum("nij,nj->ni", basis, p-677.5)/400]
    # Density and mean historical motion, with the entire focal row excluded.
    d2 = cdist(p, bank[:, 1, :2], "sqeuclidean")
    if train:
        np.fill_diagonal(d2, np.inf)
    for width in (55, 145):
        w = np.exp(-.5*d2/width**2)
        values.append(np.log1p(w.sum(1)))
        w /= 1 + w.sum(1, keepdims=True)
        for delta in (bank[:, 1, :2][None]-p[:, None],
                      (bank[:, 2, :2]-bank[:, 1, :2])[None]):
            values.append(np.einsum("nij,nj->ni", basis, (w[..., None]*delta).sum(1))/90)
    # Sample clearance and validity in the incoming frame, not map axes.
    angle = np.arange(12)*np.pi/6
    rays = np.column_stack([np.cos(angle), np.sin(angle)])
    for radius in (45, 90, 145):
        xx, yy = np.rint(p[:, None]+radius*(rays @ basis)).astype(int).clip(0, 1354).transpose(2, 0, 1)
        for layer in hybrid.layers(key)[2:]:
            values.append(np.tanh(layer[yy, xx]/40))
    return np.column_stack(values)


def fit(split):
    design, response = [], []
    for key in ("WE", "SP"):
        bank = np.vstack(transfer_field.banks(key, split))
        x = bank[:, :2]
        design.append(features(key, x, bank, True))
        move = (bank[:, 2, :2]-x[:, 1, :2])/(x[:, 1, 2:]-bank[:, 2, 2:])
        response.append(np.einsum("nij,nj->ni", frame(x), move))
    a, b = np.vstack(design), np.vstack(response)
    center, scale = a.mean(0), np.maximum(.15, a.std(0))
    scale[15:] *= 3  # Downweight the 72 correlated terrain samples.
    a = (a-center)/scale

    def kernel(u, v):
        return np.exp(-cdist(u, v, "sqeuclidean")/36) + (u@v.T)/30 + 1

    coefficients = np.linalg.solve(kernel(a, a)+1.5*np.eye(len(a)), b)
    return lambda f: kernel((f-center)/scale, a) @ coefficients


def check(key, split, model):
    bank = np.vstack(transfer_field.banks(key, split))
    rows = transfer_check.inputs(key, 3, split)
    x = np.array([pair for _, pair, _ in rows])
    y = np.array([actual for _, _, actual in rows])
    z = combined_field.predict(key, 3, x, split)
    if key == "SP":
        z = side_rank.predict(x, z, split)
        z = destination_probe.predict(bank, x, z)
    base = outward.predict(key, x, z, split)
    local = model(features(key, x, bank))
    v = np.einsum("ni,nij->nj", local, frame(x))
    direct = base.copy()
    direct[:, :2] = x[:, 1, :2] + (x[:, 1, 2:]-base[:, 2:])*v/np.maximum(1, norm(v)[:, None])
    return np.column_stack([score(call, y) for call in (base, direct, .75*base+.25*direct)])


if __name__ == "__main__":
    print("Outward | pooled kernel | 25% pooled")
    forward = []
    for split in ("S31S1", "S31S2", "gameplay"):
        model = fit(split)
        results = []
        for key in ("WE", "SP"):
            results.append(check(key, split, model))
            report(key+" "+split, results[-1])
        report(split, np.vstack(results))
        if split != "gameplay":
            forward.extend(results)
    report("S31", np.vstack(forward))
