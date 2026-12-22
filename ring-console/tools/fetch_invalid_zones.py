"""Refresh the bundled map layers from the Apex Legends Status interactive map."""
from __future__ import annotations

import argparse
import json
import math
import re
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode


ENDPOINT = "https://apexlegendsstatus.com/interactive-map"
# Keep local map IDs stable for existing screenshots, API clients and the map picker.
# ALS sometimes changes its base-map identifier when a map is revised.
MAPS = {
    "mp_rr_olympus_mu3": ("Olympus", "mp_rr_olympus_mu3"),
    "mp_rr_canyonlands_hu": ("Kings Canyon", "mp_rr_canyonlands_hu_avt"),
    "mp_rr_tropic_island_mu2": ("Storm Point", "mp_rr_tropic_island_mu2_landscape"),
    "mp_rr_desertlands_hu": ("World's Edge", "mp_rr_desertlands_mu5"),
    "mp_rr_divided_moon_mu1": ("Broken Moon", "mp_rr_divided_moon_mu1"),
}
DATA_DIR = Path(__file__).resolve().parents[1] / "ring_console" / "data" / "invalid_zones"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "RingConsole/0.2 (+local research)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def selected_build(html: str, source_id: str) -> dict:
    marker = re.search(r"\bconst\s+BOOT\s*=\s*", html)
    if not marker:
        raise ValueError("ALS map build list missing.")
    boot, _ = json.JSONDecoder().raw_decode(html, marker.end())
    if boot["map"] != source_id:
        raise ValueError(f"Expected {source_id}, got {boot['map']}. Check the base-map ID.")
    for build in boot["builds"]:
        if build["id"] == boot["v"]:
            return build
    raise ValueError(f"No selected ALS build found for {source_id}.")


def extract_image_size(html: str) -> int:
    height = re.search(r"unproject\(\[0,\s*(\d+)\]", html)
    width = re.search(r"unproject\(\[(\d+),\s*0\]", html)
    if not height or not width or height[1] != width[1] or int(width[1]) <= 0:
        raise ValueError("Missing or non-square ALS map coordinates.")
    return int(width[1])


def validate_circles(circles: list, size: int, layer: str) -> None:
    if not isinstance(circles, list) or not circles:
        raise ValueError(f"Missing or empty {layer} layer.")
    for circle in circles:
        if not isinstance(circle, dict) or any(
            type(circle.get(key)) not in (int, float) or not math.isfinite(circle[key])
            for key in ("x", "y", "radius")
        ):
            raise ValueError(f"Malformed circle in {layer}.")
        if not (0 <= circle["x"] <= size and 0 <= circle["y"] <= size and 0 < circle["radius"] <= size):
            raise ValueError(f"Out-of-range circle in {layer}.")


def fetch_map(map_id: str) -> dict:
    name, source_id = MAPS[map_id]
    page = fetch(f"{ENDPOINT}?map={source_id}")
    build = selected_build(page, source_id)
    size = extract_image_size(page)
    query = urlencode({"action": "data", "map": source_id, "v": build["id"], "k": build["key"]})
    data = json.loads(fetch(f"{ENDPOINT}?{query}"))
    if data["map"]["id"] != source_id or data["build"]["id"] != build["id"]:
        raise ValueError(f"ALS returned the wrong map or build for {name}.")
    layers = data["layers"]
    for layer in ("invalidEndZones", "endLocation"):
        validate_circles(layers.get(layer), size, layer)

    return {
        "mapId": map_id,
        "name": name,
        "sourceUrl": f"{ENDPOINT}?map={source_id}&v={build['id']}",
        "sourceMapId": source_id,
        "sourceBuild": {key: build[key] for key in ("id", "date", "season", "game_version")},
        "imageSize": size,
        "invalidEndZones": layers["invalidEndZones"],
        "endLocation": layers["endLocation"],
    }


def refresh(check_only: bool = False) -> None:
    # Fetch and validate every map before touching any working copy.
    payloads = [fetch_map(map_id) for map_id in MAPS]
    for payload in payloads:
        print(
            f"{payload['name']} ({payload['sourceBuild']['date']}): "
            f"{len(payload['invalidEndZones'])} invalid zones, "
            f"{len(payload['endLocation'])} end locations"
        )
    if check_only:
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA_DIR) as staging:
        for payload in payloads:
            path = Path(staging) / f"{payload['mapId']}.json"
            path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        for path in Path(staging).glob("*.json"):
            path.replace(DATA_DIR / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate live data without writing files.")
    refresh(check_only=parser.parse_args().check)
