"""Reference-panel registration and verified public inputs for Locked Hybrid."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


REG = {"SP": (2599.8, -17.3, 21.2), "WE": (2288.7, -1.9, -1.9), "ED": (2184.4, 4.7, 1.9)}
NAMES = {"WE": "WORLD'S EDGE", "ED": "E-DISTRICT"}
# LF-normalized hashes of Faxer07/Ring-PredictV2-Apex at f952a5f9.
HASHES = {
    "maps.json": "8103e981ae87a777ff9129a6332b87524dd0f2e9c765bfb7d922647646f965b1",
    "recordedGames.json": "e7fa3ee1a7f50f10a497ee03ed636550c7a0d71c9a4672320a44a05ef5d5d5a9",
    "zoneStats.json": "40109a2cfc2c2df98aef05ad080c558ed764b6f6c2bfb99141cd1c7660aa945b",
}
DATA = Path(__file__).parent / "data" / "faxer"


def meters(key, xy):
    width, x, y = REG[key]
    return np.asarray(xy) * (width / 1355.) + [x, y]


def pixels(key, xy):
    width, x, y = REG[key]
    return (np.asarray(xy) - [x, y]) * (1355. / width)


def _verified(name):
    raw = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError("Locked Hybrid data failed verification.")
    return json.loads(raw)


@lru_cache(maxsize=2)
def inputs(key):
    name = NAMES[key]
    config = next(m for m in _verified("maps.json") if m["name"] == name)
    rows = next(m for m in _verified("recordedGames.json") if m["map"] == name)
    stats = [s for s in _verified("zoneStats.json") if s["map"] == name]
    return config, np.asarray(rows["games"], dtype=float), stats
