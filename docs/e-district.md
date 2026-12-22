# E-District: what the game files tell us

[Open Ring Console](https://cody-raves.github.io/Ring-Console/) · Steam build **26772072** · Game **v3.0.2.40**

**We can verify the ring schedule, but not where the ring is allowed to end.** For E-District, choose **No invalid-zone mask**. The app estimates future circles from the two visible rings. It does not apply another map's exclusions, the experimental point data, or a verified E-District center rule.

## How we checked the extraction

We compared two types of map records from local client packages with saved [Apex Legends Status](https://apexlegendsstatus.com/interactive-map) layers. We used the exclusion circles to align coordinates, then checked the separate ending locations without adjusting the fit. All records below matched. Counts include repeated entries; they are not unique possible endings or predictions.

| Base map | Exclusion records | Ending-location records |
| --- | ---: | ---: |
| Kings Canyon | 434 | 131 |
| World's Edge | 316 | 93 |
| Broken Moon | 602 | 114 |
| Olympus | 160 | 69 |
| Storm Point | 286 | 28 |
| **Total** | **1,798** | **435** |

The two sources may share underlying data. Agreement checks our extraction and coordinates, not the live game's choices.

## What changed on E-District?

- **Schedule.** The `survival_ring_district` playlist block contains 37 settings, including radii, timing, speed, damage and deviation. The first five radius values are 26,500, 13,000, 8,000, 4,000 and 2,000 world units. Projected radii agreed with 32 in-game measurements to within one pixel. Knowing the size of a circle doesn't give us its center.
- **Map records.** Across 147,124 entity blocks in base, Night and Wildcard exports we found neither of the usual signatures, `info_survival_invalid_end_zone` and `info_survival_circle_end_location`. Comparing the installed base and patch for regular and Night E-District showed identical map scripts despite changes to point data. This compares one installation, not older seasons.
- **Placement points.** The base map's SPL file contains 164,943 XYZ points with a one-byte tag. On the five control maps, 9,020 of 10,160 pairs of nearby points on opposite sides of known exclusion boundaries had the same tag. The tag alone cannot reproduce the known masks. A portal-placement script also queries SPL, so finding these points is not proof of ring use.
- **Limits.** Tests of selected map textures did not reproduce Storm Point's known mask. Many other assets were not decoded or searched, and we did not trace the standard Battle Royale center selector. These results do not establish that the information is absent, server-only or deliberately hidden.

## Do predictions need an invalid-zone layer?

We can make estimates without one. We replayed 164 distinct, five-ring Public sequences from Apex Legends Status Map Atlas: 97 from Season 30 Split 2, 54 from Season 31 Split 1 and 13 from Season 31 Split 2. This is **partial coverage**, not an ALGS sample. We compared all five rings to remove repeated sequences.

Each test starts from the **two actual preceding circles**. This isolates a single prediction, not screenshot detection or a chain of guesses. The first column of scores uses [the public predictor](../ring-console/ring_console/vision.py) with the mask off. “Shrink in place” keeps the last known center and uses the same predicted radius. The other two methods are offline experiments, not options in the app.

| Target | App, no mask | Shrink in place | Terrain model (V3) | SPL tag-zero average | App center inside actual ring |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 | 47.17% | 50.43% | 60.97% | 52.78% | 147 / 164 |
| R4 | 27.23% | 30.22% | 42.21% | 39.32% | 68 / 164 |
| R5 | 32.14% | 35.74% | 36.49% | 39.45% | 84 / 164 |

Percentages are **mean circle overlap** (intersection area divided by union area), not hit rates. A center can be just inside the actual ring while much of the predicted circle lies outside. Shrinking in place beat the app's no-mask ranking on average for every round. That gives us a simple benchmark to beat before adding complexity.

V3 uses estimated terrain obstructions, not verified invalid zones. Averaging eligible tag-zero points scored below V3 for R3 and R4. The R5 gain over V3 was 2.96 percentage points, with a 95% paired bootstrap interval of −0.06 to +5.95. It lost in the newest split. We chose the tag after inspecting this sample, so the comparison is exploratory. These results do not identify the game's method or establish whether a real exclusion layer would improve forecasts.

## What we need next

Keep the current method fixed, record predictions before the next ring appears and compare against fresh matches. Keep all rounds from the same match together. Track center error and circle overlap separately by map, round and patch, including misses and failed detections. For World's Edge, test R4 from actual R2 + R3 separately from a multi-step R4 prediction that starts at R1 + R2.

More data can help tune the weights, but we will need a separate set of unseen matches to tell whether the change holds up. The optional World's Edge and Storm Point trial is a different experiment; the E-District replay numbers do not measure its accuracy.
