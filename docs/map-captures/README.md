# Ring Console | December 2026 map captures

[Download the map-only ZIP](https://github.com/cody-raves/Ring-Console/releases/download/map-captures-v1/ring-console-map-captures-v1.zip) · [SHA-256](https://github.com/cody-raves/Ring-Console/releases/download/map-captures-v1/ring-console-map-captures-v1.zip.sha256)

48 hand-collected matches: 19 World's Edge, 18 E-District and 11 Storm Point. Each folder contains four different captures showing R1 through R5. Example: `Worlds-Edge/WE-0001/R3-R4.png`. R5 needs to be visible, not closed. No R6 is required. This is a convenience sample, not a random sample of matches or an untouched evaluation set.

- [catalogue.csv](catalogue.csv) lists anonymous match IDs and folder paths. IDs stay together across frames; split datasets by match, never by frame.
- [frames.csv](frames.csv) gives the path, pixel dimensions, offsets, exceptions and SHA-256 of each exported PNG. Only the central map is included, without the surrounding HUD, player list, spectator IDs, capture timestamps or source paths. In-map icons and overlays remain.
- [rings.csv](rings.csv) lists each ring once, using the opening outer rim for R1 and the newly revealed rim for R2–R5. These are estimates from screens, not game coordinates. No model predictions or private blind-test results are included.

## Reading coordinates

The reference map is 1355 × 1355 pixels, with the origin at the top left, x rightward and y downward. To overlay a circle on its exported PNG, subtract the frame's **left_offset** from **center_x** and **top_offset** from **center_y**. Radius stays in pixels. The 1354-pixel-wide crops omit one left border column. Three images also lack 1, 5 or 26 rows at the top. No resizing or invented pixels.

**rim-fit** means the selected rim was remeasured with at least 55% edge support. **archive** denotes a historical measurement or scan frame without that standard recheck. **review** means the zone is visible but the numbers are intentionally blank. Do not substitute zeros. Rims can be partly hidden by squad markers. A weak repeated outer rim does not replace the preceding inner measurement.

An **early-scan** can reveal a later zone ahead of the usual HUD round, sometimes with three zones visible. **closing-wall** means the outer boundary is moving. **manual-stage** means the round was reviewed manually. **outer-not-reconfirmed** refers only to the repeated/outer rim. Exclude scan and closing frames for conventional stationary detection tests. For forecasting, never feed a frame that displays the target or a later zone.

Future editions should append reviewed, completed sequences only, keeping incomplete matches and ongoing tests out. The ZIP contains these same CSVs. Verify its checksum against the release, then verify the individual PNGs against frames.csv.

Original gameplay captures and map-only extracts: cody-raves / Ring Console. Apex Legends imagery belongs to its respective rights holders, Respawn Entertainment / Electronic Arts. Unofficial fan research, not affiliated with or endorsed by EA or Respawn. Please credit the capture collection and link the release when referencing it. No third-party prediction code or match dataset is bundled.
