"""Stage the browser runtime at build time, never from a user's browser."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path


VERSION = "314.0.8"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
# The two wheels are the entire dependency tree of opencv-python in this lock.
FILES = {
    "pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "opencv_python-4.11.0.86-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "469a8ba6758ec4e0bce12436da977a1db3a953e320927c3f55ca6233a5d20acf",
}
LICENSES = {
    "pyodide": (f"pyodide/pyodide@{VERSION}",
                "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5"),
    "python": ("python/cpython@v3.14.2",
               "b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231"),
    "emscripten": ("emscripten-core/emscripten@5.0.3",
                   "620a78084fc7ca97c0b5dea9abf891f3ffcadfdbf305276f099c9c4e12fc1d86"),
}


def _stage_file(path: Path, url: str, digest: str) -> None:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}; refusing to stage it.")
    path.write_bytes(data)


def stage_runtime(dest: Path) -> None:
    """Populate dest with verified, unmodified Pyodide assets and notices."""
    notices = dest / "licenses"
    notices.mkdir(parents=True, exist_ok=True)
    for filename, digest in FILES.items():
        _stage_file(dest / filename, CDN + filename, digest)
    for name, (source, digest) in LICENSES.items():
        url = f"https://cdn.jsdelivr.net/gh/{source}/LICENSE"
        _stage_file(notices / f"{name}.txt", url, digest)
    (notices / "NOTICE.txt").write_text(
        f"Pyodide {VERSION} (MPL 2.0), source: https://github.com/pyodide/pyodide/tree/{VERSION}\n"
        "Python 3.14.2 and Emscripten 5.0.3: see licenses in this directory.\n"
        "NumPy and OpenCV licenses and third-party notices are included inside\n"
        "the unmodified .whl archives under *.dist-info/licenses/ and cv2/LICENSE*.txt.\n",
        encoding="utf-8",
    )
