"""Export the public research archive from Git objects, never the working tree.

Run python tools/export.py from the site checkout, or add --check to verify it.
The sibling checkout r5-predictability-docs must contain the pinned commit.
"""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess

REVISION = "4b642f7376234139dc7bb2daf40bc3f8d5c3b3ce"
SITE = Path(__file__).resolve().parents[1]
REPOSITORY = SITE.parent / "r5-predictability-docs"
ARCHIVE = SITE / "archive"
EXPECTED = {".md": 90, ".csv": 74, ".json": 3, ".py": 38, ".png": 2}
DOWNLOADS = {".csv", ".json"}
PREDICTOR = (
    "ring-console/static/we-backtest.json",
    "ring-console/ring_console/data/field_grid_v1.json",
    "ring-console/ring_console/data/locked_pair.json",
    "ring-console/ring_console/data/worlds_edge_terrain.json",
    *("ring-console/ring_console/data/invalid_zones/mp_rr_" + m + ".json"
      for m in ("canyonlands_hu", "desertlands_hu", "divided_moon_mu1", "olympus_mu3", "tropic_island_mu2")),
)


def git(*args, data=b""):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(REPOSITORY), *args], input=data
    )


def inventory():
    # REVISION:docs scopes all paths to the committed public docs directory.
    listing = git("ls-tree", "-rlz", REVISION + ":docs")
    entries = {}
    for row in listing.rstrip(b"\0").split(b"\0"):
        header, raw_path = row.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        path = PurePosixPath(raw_path.decode("utf-8"))
        if (mode != b"100644" or kind != b"blob" or path.is_absolute()
                or ".." in path.parts or "\\" in str(path) or ":" in str(path)):
            raise ValueError(f"Unexpected public tree entry: {path}")
        entries[path] = oid, int(size)
    if Counter(p.suffix for p in entries) != EXPECTED:
        raise ValueError("Review the public file inventory before exporting a new revision")
    return entries


def build():
    entries = inventory()
    # Only read report text and the two public download formats. Other assets
    # are indexed by name and byte size; no source or image content is bundled.
    wanted = [p for p in entries if p.suffix in DOWNLOADS or p.suffix == ".md"]
    request = b"".join(entries[p][0] + b"\n" for p in wanted)
    blobs = BytesIO(git("cat-file", "--batch", data=request))
    reports, files, output = [], [], {}
    for path, (oid, size) in entries.items():
        if path.suffix != ".md":
            files.append({"path": str(path), "size": size})
            if path.suffix not in DOWNLOADS:
                continue
        if blobs.readline().split() != [oid, b"blob", str(size).encode("ascii")]:
            raise ValueError(f"Unexpected blob header: {path}")
        payload = blobs.read(size)
        if len(payload) != size or blobs.read(1) != b"\n":
            raise ValueError(f"Incomplete blob: {path}")
        if path.suffix == ".md":
            reports.append({"path": str(path), "text": payload.decode("utf-8")})
        else:
            output[PurePosixPath("files") / path] = payload
    if blobs.read(1):
        raise ValueError("Extra blob data")
    for name in PREDICTOR:
        payload = git("cat-file", "blob", REVISION + ":" + name)
        json.loads(payload)
        files.append({"path": name, "size": len(payload), "category": "predictor"})
        output[PurePosixPath("files") / name] = payload
    catalog = {"revision": REVISION, "reports": reports, "files": files}
    output[PurePosixPath("catalog.json")] = (
        json.dumps(catalog, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    output[PurePosixPath("hybrids.json")] = git(
        "cat-file", "blob", REVISION + ":ring-console/pages/hybrids.json")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    output = build()
    if ARCHIVE.resolve() != ARCHIVE:
        raise ValueError("Archive must be a local directory")
    expected_paths = set(map(str, output))
    for entry in ARCHIVE.rglob("*"):
        relative = entry.relative_to(ARCHIVE).as_posix()
        if entry.resolve() != entry or (entry.is_file() and relative not in expected_paths):
            raise ValueError(f"Unexpected path in archive: {entry}")
    for path, payload in output.items():
        target = ARCHIVE / path
        if not args.check:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        if target.read_bytes() != payload:
            raise ValueError(f"Archive differs from pinned revision: {path}")
    print(f"Verified {len(output)} files ({sum(map(len, output.values())):,} bytes) at {REVISION}")


if __name__ == "__main__":
    main()
