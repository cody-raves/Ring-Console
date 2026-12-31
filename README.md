# <img src="ring-console/static/rings.svg" width="32" alt=""> Ring Console

[**Map capture archive**](docs/map-captures/README.md) · 48 complete matches, 192 map-only images and downloadable ring coordinates

[**Open predictor**](https://cody-raves.github.io/Ring-Console/predictor.html) · [Research and production log](https://cody-raves.github.io/Ring-Console/) · [E-District findings](docs/e-district.md) · [Run locally or rebuild Pages](ring-console/README.md)

Estimate the next Apex Legends ring from a full-map screenshot. The GitHub Pages app processes the image in your browser. It doesn't upload your screenshot or keep a match history.

1. Choose the map and the two visible rings. Paste, drop or select a full, unzoomed screenshot.
2. Select **Predict** once. The app automatically crops the map, detects both rings, then predicts. It stops if it cannot detect the pair.
3. Check that the detected outlines follow both visible rings. The new circles are estimates. Each additional step uses the previous guess, so errors can accumulate.

## Locked Hybrid on GitHub Pages

Choose **Storm Point**, **World's Edge** or **E-District**, check **Locked Hybrid**
and select **Predict**. It returns one next-ring circle. Use the next screenshot
for the following round. The label shows which model will make the call.

Storm Point uses Hybrid2 throughout. The other two maps use the upgraded
model for R3/R4 and Faxer V2's top ending pick for R5. Those maps fetch
three verified public data files from GitHub, without sending image or ring data.
In a [28-match comparison](docs/faxer-comparison.md), Locked Hybrid averaged
**69.24%** overlap on 60 calls. The sample includes replays, not a blind
estimate of future performance. Existing defaults are unchanged.

## Opt-in Direction field

Choose **Direction field** on World's Edge or Storm Point for one prediction
from the measured pair. On 320 time-ordered Atlas matches, mean overlap for
R3 / R4 / R5 changed from 47.69% / 31.61% / 34.95% to **68.30% / 48.96% / 43.68%**.
On 27 hand-recorded calls it dropped from 67.73% to 52.20%, so defaults
are unchanged. [Per-map scores, hit counts and limitations](docs/direction-field.md).

## Offline research

[R5 predictability: confidence, similar openings, backup picks and the 100-game test](docs/r5-predictability.md)

[Selection V2 through V3.0: interactive comparison](https://cody-raves.github.io/Ring-Console/#selection) · [V3.0 methods and results](docs/r5-predictability.md#r5-selection-v30) · [Aggregate CSV](docs/r5-selection-v2-v30.csv)

[Faxer V2 vs Ring Console: 28 screenshot matches, 580 historical paths and spectator R5 detection](docs/faxer-comparison.md)

[R5 learning and validation: independent adviser, selector and rule checks](docs/learning-validation.md)

[Unified engine: single screenshot and match tracking](docs/unified-engine.md)
compares an experimental next-ring selector with the unchanged app and
research baselines. Local prototype only; not part of the Pages predictor.

[Screenshot detector V2: player borders and covered late rings](docs/screenshot-detector-v2.md) ·
[Elite80 v3: location, direction and distance through R5](docs/elite80-v3.md) ·
[Elite80 v2: learning to rank 80% winners](docs/elite80-v2.md) ·
[Adaptive Distillation V1: candidate coverage, selection and fresh test protocol](docs/adaptive-distillation.md) ·
[Frozen roster specialization, selection and ceilings](docs/roster-selection.md) ·
[Hybrid 2 vs 3 R5 selection audit](docs/hybrid-switch.md) ·
[Four-signal pre-reveal confidence indicator](docs/confidence-four.md) ·
[Can model agreement flag a stronger call before reveal?](docs/model-agreement.md) ·
[Could we recognize an exceptional match at R2?](docs/opening-flag.md) ·
[Does better travel distance improve circle overlap?](docs/travel-overlap.md) ·
[R4 and R5 travel distance without predicting direction](docs/travel-distance.md) ·
[Do edge pulls repeat with a turn?](docs/edge-chain.md) ·
[Where accurate paths disappear during shortlisting](docs/shortlist-loss.md) ·
[Precision sensitivity, reveal gains and shortlist limits](docs/precision.md) ·
[Selector forensics and six-family campaign](docs/selector.md) ·
[Raven-inspired geometry and ending elimination](docs/raven.md) ·
[Zero-tag SPL selection, reverse travel and Raven's gap](docs/spl-fixed.md) ·
[SPL placement and edge-biased reverse travel](docs/spl-edge.md) ·
[Generator fingerprints and prediction ceilings](docs/fingerprint-audit.md) ·
[Rolling triangle axes and chain selection](docs/triangle-axes.md) ·
[Timmy-inspired geometry and frozen selection](docs/timmy-geometry.md) ·
[Future ring feasibility and four terrain comparisons](docs/future-space.md) ·
[Available terrain directions at ring contact](docs/contact-directions.md) ·
[Terrain at ring contact and frozen selection](docs/contact-terrain.md) ·
[Weighting frozen sequences by movement probabilities](docs/motion-weight.md) ·
[Opening vector and movement budget: counter-pulls vs corrections](docs/opening-budget.md) ·
[R1–R2 corridor, sideways drift and reversals](docs/opening-corridor.md) ·
[R1 seed triangle: early pull or fixed destination?](docs/seed-triangle.md) ·
[Ending-zone entities across R1–R5 vs chance](docs/entity-paths.md) ·
[When to trust each selector: 28 decisive matches](docs/selector-trust.md) ·
[Complete hits first, overlap second](docs/hit-first.md) ·
[Six selection tests on unchanged shortlists](docs/shortsix.md) ·
[Five geometry checks on frozen shortlists](docs/geometry49.md) ·
[Reverse generator vs 8,192-sequence baseline](docs/reverse-sampler.md) ·
[Hybrid reverse-generation challenger](docs/hybrid-reverse.md) ·
The hybrid gained 5.94 points over frozen on E-District but lost 1.53
overall. Includes separate R3, R4 and R5 searches and a matched control.

[R5Reloaded geometry vs historical matches](docs/r5-geometry.md) ·
Reverse direction differs sharply at R2→R1. Includes an independent simulator
and map-by-map checks of all four observed transitions.

[Distribution signals and E-District transfer](docs/dist6.md) ·
E-District settings improved Storm Point Public overlap but lost on ALGS.
Whole-path support was the strongest distribution signal tested on E-District.

[Five checks on selection and scoring](docs/factors.md) ·
Removing distribution signals cost E-District 6.88 overlap points.
Optimizing full-path hits directly did not improve pooled hit rate.

[Four search campaigns across five seeds](docs/opt4.md) ·
All 20 E-District comparisons beat frozen on the same 13 archive matches,
none did on Storm Point, and no campaign averaged an overall improvement.

[Ring priorities by map](docs/anchor6.md) ·
R3 on World's Edge, R5 on Storm Point and equal weighting on E-District
gained 2.90 points over equal selection but tied the frozen forecasts.

[Simple versus combined selection](docs/simple6.md) ·
Simple rules gained 2.02 points over combined on the archive but trailed
frozen forecasts. E-District favored combined, especially at R4.

[Five selectors on the frozen top 50](docs/five-selection.md) ·
None beat frozen forecasts overall across 193 matches. E-District's
confidence selector gained 8.80 points on just 13 archive matches.

[Unified whole-path selection](docs/unified50.md) ·
Separate 50-generation searches retained a three-ring hit in 173 of 193
archive shortlists at 50, but final overlap trailed frozen forecasts.

[Second-stage selection: 50 → 10 → 3 → 1](docs/second50.md) ·
All 209 selected paths nested. Archive overlap reached 33.58%,
below the frozen forecasts at 36.65%.

[Six selection experiments, 50 generations](docs/selection50.md) ·
R5 top-50 center coverage rose from 47.2% to 89.1%, but first-pick
overlap did not reliably improve overall.

[Generation versus selection audit](docs/path-audit.md) ·
All 193 archive pools contained a three-ring center hit. Only 90 had
one among the 50 highest-ranked paths.

[One complete R3–R5 path](docs/opening-joint.md) ·
All 193 archive paths nested. Overlap gained 0.36 points over independent
hotspots but trailed frozen forecasts by 2.86 points.

[Strongest hotspot vs average](docs/opening-hotspot.md) ·
Peak selection gained 4.95 overlap points over averaging but trailed
the frozen forecasts by 3.22 points on the archive.

[Opening-only sequence heatmaps](docs/opening-paths.md) ·
1.71 million proposed paths. R5 coverage reached 77.2% in 30.2% of
the possible center area, without a clear gain over equal-area frozen forecasts.

[Reverse reconstruction from measured centers](docs/reverse50.md) ·
Six tracks, 50 generations per map and step. R4 and R3 improved;
adding R5 to R4 and R3 did not reliably improve R2.

[Reverse reranking of frozen candidates](docs/reverse-rerank.md) ·
Archive overlap fell 5.58 points; the hand-capture gain was inconclusive.
Keep the frozen pick.

[Reverse-generation challenger](docs/reverse-challenger.md) ·
22% lower reverse error versus the earlier simulator. Forward overlap
beat the original on the archive but not the stronger frozen control.

[Working backward from R5](docs/reverse-r5.md) ·
193 evaluation matches. Mountain-free area differed most at R4 and R3;
map boundaries explained much of the R1 pattern. No live changes.

[Four independent pull detectors](docs/binary50.md) ·
1,080,000 evaluations. Counter-pull and continuation beat historical
frequencies, but no detector clearly beat the four-way model.

[Predict pull type before direction](docs/pull50.md) ·
The classifier identified 301 of 621 pulls. Switching headings by
predicted type reduced overlap by 9.15 points. No deployment.

[Direction and recombination](docs/heading50.md) ·
The 50-generation heading search did not improve angular error overall.
Combining heading and travel adjustments lost 2.12 overlap points.

[Fixed-heading travel test](docs/distance50.md) ·
Travel error fell 19.6% across 621 historical calls, but mean overlap
lost 2.04 points. The frozen predictors remain unchanged.

[Triangle-only search across nine targets](docs/triangle50.md) ·
Selected pairs lost 2.50 overlap points. Standalone gap adjustments
improved all three Storm Point targets in historical replay.

[50 generations across nine targets](docs/long50.md) ·
270,000 evaluations. Historical overlap was flat; five fewer severe
misses came with eight fewer excellent calls. No predictor changes.

[Ring-specific search and repeatability](docs/ring-campaign.md) ·
Two ten-generation searches agreed on five gains and four losses.
World's Edge R3 gained 1.36 overlap points; overall overlap was flat.

[Six parallel searches by map](docs/parallel-campaign.md) ·
1,728 historical attempts. World's Edge gained 1.14 overlap points,
Storm Point was flat, and E-District had only 15 comparison matches.

[Rapid selector tests and historical heatmaps](docs/selector-lab.md) ·
The selected blend gained 0.61 overlap points on 660 replay calls.
Same-stage heat helped R3 on all three maps but lost ground overall.

[Mountain area: no rule vs 0–100% cutoffs](docs/mountain-area-sweep.md) ·
Gradual clearance preference best explained overall historical headings.
A 50% candidate filter changed four of 540 Pair v1 predictions.

[Testing the 50% playable-area claim](docs/playable-floor.md) · Measured
3,733 complete Public and ALGS rings. Mountain clearance fits a majority
rule but does not identify a 50% cutoff.

[Invalid-zone audit](docs/invalid-zone-audit.md) · Both maps passed stored
alignment checks. Added invalid-zone corrections reduced mean overlap at
R4 and R5. Final-point restrictions remain unverified.

[Six checks on consecutive pulls](docs/strength-changes.md) · Across 431
historical R4/R5 calls, the locked correction improved mean overlap by 1.18
points but reduced excellent calls from 61 to 54. No model change.

[Geometry checks on frozen predictions](docs/geometry-risk.md) · Blending only
after a switch in pull strength reduced severe misses from 75 to 61 but also
reduced high hits from 137 to 131. Historical replay only.

[Bearing confidence](docs/bearing-confidence.md) · Selective travel improved
R3 overlap by 4.80 points, but severe misses rose across all stages combined
and direct frozen-model predictions still averaged higher. No deployment.

[Bearing vs travel](docs/split-pull.md) · Better distance estimates recovered
242 of 323 hard pulls, but extending uncertain headings increased severe misses.
No change to prediction defaults.

[Stage-specific terrain sweep](docs/terrain-sweep.md) · 660 historical reveals.
Terrain-first reduced severe misses from 113 to 56 but missed all 323 hard pulls.
Hand-recorded mean overlap was essentially flat. No deployment.

[Triangle chains and terrain](docs/triangle-chains.md) · 749 historical matches.
R4 counter-pulls were more common with mountains ahead (68.7% vs 29.1%).
Only 19 projected R5 circles had substantial mountain coverage. No deployment.

[S31 transfer trial](docs/direction-field.md#offline-transfer-trial)
· Adding tournament history and a World’s Edge R3 adjustment moved mean
overlap from 54.70% to 55.84% on 477 calls. Large misses fell from 105
to 93, but ≥80% hits also fell from 98 to 96. Not deployed.

[Direction field: time-ordered replay](docs/direction-field.md) · 320 later Public paths.
Mean overlap on R3 / R4 / R5: 68.17% / 48.33% / 45.20%. The field regressed
on the separate gameplay check. The compact option above is a different model.
An additional World’s Edge R3 terrain test moved mean overlap from 71.00%
to 71.87% and ≥80% hits from 56 to 67 of 164, but missed one more reversal.

[World’s Edge and Storm Point: paired next-ring results](docs/ring-behavior.md) · 590 Atlas paths and 10 gameplay matches. These experiments are separate from the browser predictor.

## World’s Edge: before and after

8 recorded matches, 22 observed next rings. The percentages measure **mean ring overlap** (intersection divided by union), not the chance a prediction is right. Each reveal has equal weight. Both models use the same two observed circles; no chained predictions or missing reveals count.

| Target | Reveals | Classic | Updated | Change |
| --- | ---: | ---: | ---: | ---: |
| R3 | 8 | 38.45% | 67.90% | +29.45 pp |
| R4 | 8 | 28.57% | 71.03% | +42.46 pp |
| R5 | 6 | 28.90% | 86.20% | +57.30 pp |
| **All** | 22 | 32.25% | 74.03% | +41.78 pp |

Changes are in percentage points (pp) using the displayed scores. These are retrospective results on a small set that informed tuning, not independent validation. [Aggregate data](ring-console/static/we-backtest.json).

## What's new

- **World's Edge:** the default now predicts just the next ring (Gap V2 for R3, WE V5 for R4–R5). Check the rim gap, turn and other estimates below the prediction. Uncheck both next-ring options to see the classic chain through R5.
- **Storm Point:** the optional trial still estimates one ring. Leave it off for the classic chain.
- **Five map layers:** World's Edge, Storm Point, Broken Moon, Kings Canyon and Olympus use invalid ending circles from [Apex Legends Status](https://apexlegendsstatus.com/interactive-map). **Show invalid zones** toggles visibility only.
- **E-District:** select **No invalid-zone mask** for a geometry-only estimate. We verified ring sizes and timing, but not an exclusion map. [See what the data mining actually showed](docs/e-district.md).

Source lives in [ring-console/](ring-console/). The separate [gh-pages branch](https://github.com/cody-raves/Ring-Console/tree/gh-pages) contains only the static site and browser runtime.
