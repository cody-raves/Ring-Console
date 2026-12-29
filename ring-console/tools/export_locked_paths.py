"""Rebuild the R2 movement kernels and Sobol constants, not needed at runtime.

Usage: python -B tools/export_locked_paths.py INPUT.json OUTPUT.npz

INPUT contains {"ED": [...], "WE": [...]}. Each entry is a pair of R2 and
R3 (x,y,radius) triples on the 1355 pixel reference panel in frozen bank
order. Only the start in metres and the unit-limited movement per available
pixel go in the model. No IDs, source radii, later rounds or images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def kernels(key, rows):
    registration = {"ED": (2184.4, 4.7, 1.9), "WE": (2288.7, -1.9, -1.9)}
    width, x, y = registration[key]
    pairs = np.asarray(rows, dtype=float)
    count = {"ED": 3731, "WE": 2140}[key]
    if pairs.shape != (count, 2, 3) or not np.isfinite(pairs).all():
        raise ValueError(f"Invalid {key} movement inputs")
    start, stop = pairs[:, 0], pairs[:, 1]
    room = start[:, 2] - stop[:, 2]
    if (room <= 0).any() or (stop[:, 2] <= 0).any():
        raise ValueError("Expected positive shrinking radii")
    origins = start[:, :2] * (width / 1355.) + [x, y]
    vectors = (stop[:, :2] - start[:, :2]) / room[:, None]
    vectors /= np.maximum(1., np.linalg.norm(vectors, axis=1))[:, None]
    return np.column_stack((origins, vectors))


def sobol():
    # Store one digital shift and 17 XOR direction vectors, not 524288 floats.
    uv = qmc.Sobol(4, scramble=True, bits=30, seed=5060).random_base2(17)
    raw = (uv * (1 << 30)).astype("<u4")
    i = 1 << np.arange(17)
    directions = raw[i] ^ raw[i - 1]
    test = np.empty_like(raw)
    test[0] = raw[0]
    for stride, direction in zip(i, directions):
        test[stride::2*stride] = direction
    np.testing.assert_array_equal(np.bitwise_xor.accumulate(test, axis=0), raw)
    return np.vstack((raw[0], directions))


def export(rows, output):
    arrays = {key: kernels(key, rows[key]) for key in ("ED", "WE")}
    with output.open("xb") as stream:
        np.savez_compressed(stream, sobol=sobol(), **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(json.loads(args.source.read_bytes()), args.output)
