# Updating the research dashboard

This is the GitHub Pages branch. The public docs on main remain the source of truth. The dashboard uses a **reviewed snapshot**, not a live crawl of working directories or an upload service.

1. Fetch the public main commit into a sibling checkout named `r5-predictability-docs` (or set `REPOSITORY` in `export.py`). Review changes to published files. Update the pinned revision, expected counts and explicit predictor file list in `tools/export.py`. Never export the local working copy. Review any files that have been removed before updating the snapshot.
2. Run `python -B tools/export.py`. The export includes the original report text, CSV and JSON bytes, and links to the versioned source of other assets. Add one [topic, title, takeaway] entry per new docs report to `tools/topics.json`. Keep any new comparison tied to one source section and its original cohort. The production log and Season 31 chart share the data in `research.js` with `classic.html`.
3. Map previews are distributed with the site. To regenerate them, use PowerShell 7 with FFmpeg and ffprobe on PATH: `./tools/pack-maps.ps1 -ZipPath <verified-map-captures-v1.zip>`. Only the opening frames from the public release are converted. The SVG overlays use the released coordinates and frame offsets. Missing measurements stay blank.
4. Check `python -B tools/export.py --check`, then run `python -B -m http.server 8766 --bind 127.0.0.1` here. With Playwright for Python and Chrome installed, run `python -B tools/check-site.py` from a second terminal. The checks derive the expected version list and counts from the snapshot.
5. Inspect the diff and deploy only reviewed files to gh-pages. Keep predictor assets, runtime, and .nojekyll when refreshing this dashboard. A predictor-only rebuild must not overwrite the research index or archive.

The report catalog is also available at `archive/catalog.json`. Paths are relative to the pinned docs tree except for predictor JSON paths, which start at the repository root. The data explorer serves the original CSV and JSON at `archive/files/<path>`.

The R5 comparison (#selection) reads `docs/r5-selection-v2-v30.csv` from the snapshot. Counts are integers; only mean first IoU is already a percentage. Preserve the history, paired and fresh cohorts separately and never fill an unavailable top-five score with zero. This filename is a stable download URL, not an upper limit. The dashboard discovers consecutive versions through V9.9, newest first. It uses the dashboard script’s revision query string to refresh the report, topic, and scores together.

## Selection releases

The private benchmark runner verifies the forecast receipt, tests, independent scoring and replay before it generates an aggregate report, CSV, and research log. Only the fixed historical, matched and recent samples are comparable here. A new benchmark population requires a separate review. A local browser test checks every model and metric on the candidate site before the publisher pushes main and gh-pages together. Raw forecasts and model weights stay local. Publishing a study does not change the live predictor.
