"""Build the standalone Pages site. No Flask or user data enters this directory."""
import sys
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

from fetch_invalid_zones import MAPS
from pages_runtime import FILES, LICENSES, stage_runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ring_console.backtest import render_index
OUTPUT = ROOT / "build" / "Ring-Console"
STATIC = ROOT / "static"
PAGES = ROOT / "pages"
ENGINE = ["ring_console/__init__.py", "ring_console/vision.py", "ring_console/invalid_zones.py",
          "ring_console/locked.py", "ring_console/locked_inputs.py", "ring_console/locked_pair.py",
          "ring_console/locked_heat.py", "ring_console/locked_paths.py",
          "ring_console/data/locked_pair.json", "ring_console/data/locked_paths.npz",
          "ring_console/trial.py", "ring_console/worlds_edge.py",
          "ring_console/grid_model.py", "ring_console/data/field_grid_v1.json",
          "ring_console/data/worlds_edge_terrain.json",
          *(f"ring_console/data/invalid_zones/{map_id}.json" for map_id in MAPS)]
ASSETS = {"app.js": STATIC, "styles.css": STATIC, "rings.svg": STATIC,
          "index.html": PAGES, "research.css": PAGES, "research.js": PAGES,
          "browser.js": PAGES, "worker.js": PAGES}


def build(dest: Path = OUTPUT):
    dest.mkdir(parents=True, exist_ok=True)
    expected = {
        "predictor.html", "engine.zip", ".nojekyll", *ASSETS,
        *(f"runtime/{name}" for name in FILES),
        *(f"runtime/licenses/{name}.txt" for name in [*LICENSES, "NOTICE"]),
    }
    extra = [p for p in dest.rglob("*") if p.is_symlink() or
             (p.is_file() and p.relative_to(dest).as_posix() not in expected)]
    if extra:
        raise ValueError(f"Unexpected files in Pages output: {extra}. Use a clean directory.")

    html = render_index(STATIC)
    html = html.replace('/static/flask.js', './browser.js').replace('/static/', './')
    html = html.replace('<!-- processing-note -->', (
        '<p class="processing-note"><strong>Private to this tab</strong>'
        'Your screenshot and results stay in this browser. Nothing is uploaded.</p>'
    ))
    html = html.replace('<title>', (
        '<meta http-equiv="Content-Security-Policy" content="'
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
        "connect-src 'none'; worker-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'none'\">\n    <title>"
    ))
    if './browser.js' not in html or 'flask.js' in html or '/api/' in html:
        raise ValueError("Pages must use the browser adapter exclusively.")
    html = html.replace('<p>Apex zone predictor</p>',
                        '<p><a href="./index.html">Research &amp; production log</a></p>')
    (dest / "predictor.html").write_text(html, encoding="utf-8")
    (dest / ".nojekyll").touch()
    for name, folder in ASSETS.items():
        copyfile(folder / name, dest / name)
    with ZipFile(dest / "engine.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in ENGINE:
            archive.write(ROOT / name, name)
    stage_runtime(dest / "runtime")
    print(f"Built {dest}")


if __name__ == "__main__":
    build()
