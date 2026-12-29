"""Rebuild the locked pair kernels; this is not needed by the Pages app.

Usage: python -B tools/export_locked_pair.py S30.json terrain.json locked_pair.json

S30.json contains {"SP": [...], "WE": [...]} using Public S30S1 and S30S2 only.
Each item is four (x,y,radius) triples for rings 2–5 on the 2048 grid.
The terrain input contains a "Storm Point" entry in the obstructions-v1 format.
The output contains no trajectory identifiers or split membership.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def kernels(key, rows):
    raw = np.asarray(rows)
    count = {"SP": 130, "WE": 152}[key]
    if (raw.shape != (count, 4, 3) or not np.isfinite(raw).all()
            or not np.equal(raw, np.rint(raw)).all() or (raw[:, :, 2] <= 0).any()
            or (np.diff(raw[:, :, 2], axis=1) >= 0).any()):
        raise ValueError(f"Invalid {key} movement inputs")
    raw = raw.astype(int)
    model = {"endings": sorted(set(map(tuple, raw[:, -1, :2].tolist())))}
    # Keep only the WE R3 and R4 priors: its R5 route uses the V2 engine.
    for target in ((3, 4, 5) if key == "SP" else (3, 4)):
        start, end = raw[:, target - 3], raw[:, target - 2]
        ratio = .5
        if target == 3:
            ratio = 105.4 / 198 if key == "SP" else 400 / 650
        motion = (end[:, :2] - start[:, :2]) / (start[:, 2:3] * (1 - ratio))
        by_center = defaultdict(list)
        for center, step in zip(start[:, :2].tolist(), motion):
            by_center[tuple(center)].append(step)
        model[str(target)] = [[*xy, len(votes), *np.sum(votes, axis=0).tolist()]
                              for xy, votes in sorted(by_center.items())]
    return model


def export(rows, terrain, output):
    result = {
        "source": "Atlas Public S30S1 + S30S2. Per-stage spatial kernel centers on the 2048 grid, "
                  "multiplicity and summed unit-room displacements.",
        "spTerrain": terrain["Storm Point"],
        "SP": kernels("SP", rows["SP"]),
        "WE": kernels("WE", rows["WE"]),
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        text = json.dumps(result, separators=(",", ":"), allow_nan=False)
        stream.write(text.replace(',"', ',\n"').replace('],[', '],\n[') + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("terrain", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(json.loads(args.source.read_bytes()), json.loads(args.terrain.read_bytes()), args.output)
