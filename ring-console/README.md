# Ring Console

Apex Legends ring prediction from a player's full-map screenshot.

## Browser version

[Open Ring Console on GitHub Pages](https://cody-raves.github.io/Ring-Console/).
Choose the map and visible ring pair, then paste, drop, or choose a screenshot.
Select **Predict** once to crop the map, detect both rings and predict in order.
Check the two detected outlines before relying on the forecast. If detection
fails, check the ring pair and use a full, unzoomed screenshot.

**Locked Hybrid** is an optional Pages mode for Storm Point (Hybrid2 on R3–R5),
World's Edge and E-District (upgraded R3/R4, Faxer V2 R5). It gives one
prediction from the visible pair. Choose another mode by checking it, or
uncheck the active mode for the classic chain. On a map change, select the
mode again. This option is not part of the local Flask UI.

For World's Edge and E-District the worker fetches three public JSON files
from [Faxer07's pinned data release](https://github.com/Faxer07/Ring-PredictV2-Apex/tree/f952a5f9be44fd2132be50171ae9c79b982b5e7a)
on first use (about 0.6 MB). It verifies SHA-256 after normalizing CRLF to
LF. A failed download or verification stops that forecast. No executable
or archive from Faxer is bundled. See [model credits and comparisons](../docs/faxer-comparison.md).

World's Edge defaults to one next-ring estimate: **Gap V2** for R3, **WE V5**
for R4 and R5. Each estimate uses only the two visible rings, a local terrain
layer and the map's invalid zones and listed endings. The gap is the
shortest distance between the rims, shown in pixels and as a percentage
of the larger radius. A borderline gap is within two reference pixels of
the contact threshold. Touching does not guarantee a continued pull.

**Direction field** is an experimental single-ring option on World's Edge
and Storm Point. It uses an aggregate movement grid, not a match database.
It improved historical averages but regressed on hand-recorded games.
See the [paired comparison](../docs/direction-field.md).

Turn off all next-ring options to use the classic chain through R5.
The older trial remains available on World's Edge and Storm Point.
For E-District select **E-District**; it has no invalid-zone mask.
See the [research findings](https://github.com/cody-raves/Ring-Console/blob/main/docs/e-district.md).

The Pages build runs the same Python detector through Pyodide in a dedicated
Web Worker. The first image triggers a download of about 27 MB of code and
data from the site itself. No screenshot or result is sent to a server, saved to
browser storage, or included in the URL. **Clear screenshot and results** also
stops the worker. Clearing does not delete your original file or clipboard.

### Rebuild and preview

```powershell
.\.venv\Scripts\python.exe -B tools\build_pages.py
.\.venv\Scripts\python.exe -m http.server 5052 --bind 127.0.0.1 --directory build
```

Open `http://127.0.0.1:5052/Ring-Console/`. The build uses the standard library;
the first build fetches checksum-pinned runtime files. Rebuild after changing the
map data, detector, or UI. Only the **contents** of `build/Ring-Console/` belong
at the root of the separate `gh-pages` branch. Do not publish the project folder,
local test server, `work/`, or screenshots. Review staged files before publishing.

For an optional local browser test run
`python tools/verify_pages.py "path-to-your-Worlds-Edge-screenshot.png"`
and open the printed loopback URL. Use a full map with R1 and R2 visible.
The test fixture is served only at a temporary local URL, outside the build.
Stop the test server with Ctrl+C when finished.

## Local Flask version

For development only. Unlike the Pages build, this version posts images to
the local Flask process and writes debug images under `work/`.

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Open `http://127.0.0.1:5050`, then paste, drop, or upload a full-map screenshot.

Run `python -B -m unittest discover -s tests` from this directory for the offline regression tests.

## Current Flow

1. Detects and crops the centered map square from a full 16:9 screenshot.
2. Detects the two visible ring circles with OpenCV. For R2 + R3 or R3 + R4
   it first finds the storm edge, then checks for a pale rim inside it.
   The two radii are measured independently; touching rings are allowed.
   If the top appears cut off, recapture the full, zoomed-out map.
3. Assigns the larger circle as the earlier ring.
4. Predicts one ring in a next-ring mode, or a sequence in classic mode.
5. Draws detected and predicted rings over the cropped map.

## Historical scores

The browser and Flask versions embed the same aggregate
[summary](static/we-backtest.json). Compare the two models on the same
observed pair for each reveal, never on an earlier predicted circle.
Report the mean intersection-over-union (IoU) of the predicted and actual
disks. Count each reveal once, including misses, and omit missing reveals.
Rebuild after refreshing the summary and update the repository README with
the same numbers. Do not publish private match records or screenshots.

## Invalid-zone data

The predictor reads local copies of the Apex Legends Status invalid ending circles.
These are not mountain masks or a complete survey of playable terrain. The map
and POI labels come from the uploaded screenshot. **Show invalid zones** only
changes the overlay. Choose **No invalid-zone mask** to disable the constraint.

The crop panel shows the ALS build date. To check or refresh all five maps:

```powershell
.\.venv\Scripts\python.exe tools\fetch_invalid_zones.py --check
.\.venv\Scripts\python.exe tools\fetch_invalid_zones.py
```

The importer follows the selected base-map build, verifies both circle layers,
and records its source URL and revision. Local map IDs stay stable even if the
ALS source IDs differ. Restart the app after a refresh to clear cached layers.
