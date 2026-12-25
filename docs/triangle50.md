# Triangle-only adjustments: 50 generations across nine targets

**Keep the frozen predictions.** The selected combinations gained 3.97 percentage points of mean overlap in development but lost 2.50 points on separate historical comparison matches. All nine selected pairs lost overlap. This is evidence of overfitting in this search, not evidence that ring geometry is irrelevant.

Across 621 calls the generation-50 rules helped 197, hurt 236 and tied 188. There were 77 severe misses instead of 73 and 96 excellent predictions instead of 135. Every final winner appeared by generation 21. Searching longer did not repair the losses.

## The most useful lead: distance without steering

The standalone length rules kept the frozen heading and adjusted travel. They cut severe misses from 73 to 63 and mean center error from 32.72 to 32.34 pixels, but lost nine excellent calls and 0.09 points of mean overlap. No standalone family improved pooled mean overlap.

On **Storm Point**, three independently selected length rules all used the unspent fraction of the last pull's travel (gap). R3 and R4 used nearly identical weights after softer pulls. These are exploratory leads for fresh matches, not post hoc replacements.

| Storm Point | Gap weight | When | Change pp | 95% interval |
|---|---:|---|---:|---:|
| R3 | 49% | Last pull below 90% | +0.57 | +0.12 to +1.14 |
| R4 | 46% | Last pull below 90% | +0.61 | −0.61 to +1.75 |
| R5 | 71% | Last turn at least 90° | +0.53 | −0.89 to +1.94 |

Example: after a 60% pull, gap proposes 40% of the next available travel along the frozen heading. At 49% weight the adjusted distance is 51% of the frozen distance plus 49% of that proposal. On SP R5 adding a repeated turn after triangle compression to the gap rule changed +0.53 to −2.36.

## Search checkpoints and standalone families

Numbers 10, 25 and 50 are cumulative development leaders. Named rows use the best eligible single proposal from that family per target, with control fallback. IoU is disk intersection over union. Center error is in pixels on the 1,355-pixel map. Severe means IoU below 20%; excellent means at least 80%.

| Strategy | Development IoU % | Comparison IoU % | Change pp | 95% interval pp | Center error | Severe | Excellent |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 52.75 | 54.329 | 0.00 | 0.00 to 0.00 | 32.72 | 73 | 135 |
| 10 | 56.63 | 51.747 | -2.58 | -3.97 to -1.17 | 35.02 | 77 | 97 |
| 25 | 56.72 | 51.833 | -2.50 | -3.89 to -1.08 | 34.81 | 77 | 96 |
| 50 | 56.72 | 51.833 | -2.50 | -3.89 to -1.08 | 34.81 | 77 | 96 |
| Angles | 55.27 | 52.558 | -1.77 | -2.92 to -0.64 | 34.59 | 81 | 113 |
| Lengths | 54.27 | 54.237 | -0.09 | -0.71 to +0.53 | 32.34 | 63 | 126 |
| Area | 54.88 | 53.893 | -0.44 | -1.27 to +0.37 | 32.88 | 74 | 124 |
| Centers | 54.35 | 53.892 | -0.44 | -1.24 to +0.38 | 33.21 | 68 | 127 |
| Mirror | 55.32 | 52.583 | -1.75 | -2.81 to -0.70 | 34.00 | 73 | 117 |
| Chain / path | 54.68 | 53.343 | -0.99 | -1.78 to -0.25 | 33.19 | 75 | 126 |

## Selected combinations

| Target | Calls | Development change pp | Frozen % | Selected % | Comparison change pp | 95% interval pp | Severe | Excellent |
|---|---:|---:|---:|---:|---:|---|---|---|
| WE R3 | 108 | +2.19 | 69.03 | 64.92 | -4.11 | -6.86 to -1.54 | 0 → 0 | 42 → 27 |
| WE R4 | 104 | +2.12 | 42.37 | 41.54 | -0.83 | -4.11 to +2.34 | 25 → 18 | 9 → 2 |
| WE R5 | 102 | +6.87 | 43.91 | 40.80 | -3.11 | -8.32 to +2.01 | 17 → 26 | 9 → 4 |
| SP R3 | 93 | +3.72 | 64.61 | 62.69 | -1.92 | -4.16 to +0.30 | 5 → 4 | 29 → 24 |
| SP R4 | 93 | +1.06 | 56.09 | 55.71 | -0.38 | -1.54 to +0.75 | 12 → 13 | 23 → 21 |
| SP R5 | 89 | +4.20 | 50.68 | 48.32 | -2.36 | -6.15 to +1.23 | 12 → 10 | 20 → 16 |
| ED R3 | 15 | +7.09 | 63.72 | 56.38 | -7.34 | -14.03 to -0.92 | 0 → 0 | 3 → 2 |
| ED R4 | 12 | +11.25 | 39.30 | 27.87 | -11.43 | -24.87 to -0.34 | 2 → 4 | 0 → 0 |
| ED R5 | 5 | +11.34 | 46.73 | 40.72 | -6.01 | -23.06 to +16.42 | 0 → 2 | 0 → 0 |

## Standalone change by target (pp)

| Target | Angles | Lengths | Area | Centers | Mirror | Chain / path |
|---|---:|---:|---:|---:|---:|---:|
| WE R3 | -3.89 | +0.82 | -0.34 | -0.67 | -0.25 | +0.02 |
| WE R4 | -1.04 | -0.19 | +1.14 | -0.42 | -3.18 | -0.44 |
| WE R5 | -3.25 | -2.40 | -2.14 | +0.04 | -2.77 | -5.12 |
| SP R3 | -1.42 | +0.57 | +0.01 | +0.19 | +0.02 | +0.03 |
| SP R4 | +0.01 | +0.61 | +0.10 | -0.36 | -2.65 | +0.33 |
| SP R5 | +0.39 | +0.53 | +0.27 | +1.52 | +0.93 | +1.03 |
| ED R3 | -6.78 | -1.23 | -0.73 | -8.14 | -8.11 | -7.02 |
| ED R4 | +2.16 | -1.61 | -13.00 | -15.61 | -11.04 | +1.76 |
| ED R5 | -13.36 | 0.00 | -0.29 | +6.05 | -5.53 | -17.45 |

## Locked rules and changes at each checkpoint

Read each term as proposal, percent weight @ condition. Tight = strength at least 90%; soft = below. Bend = absolute turn at least 90°. cw/ccw are clockwise/counterclockwise in screen coordinates. Thin = normalized shape below 0.35; wide = at least 0.35. Compressed = shape fell since the preceding triangle.

| Target | Winning generation | A + B | Gen 10 pp | Gen 25 pp | Gen 50 pp |
|---|---:|---|---:|---:|---:|
| WE R3 | 21 | halfTurn 55@ccw + reverse 61@bend | -4.74 | -4.11 | -4.11 |
| WE R4 | 6 | incenter 53@bend + net 35@tight | -0.83 | -0.83 | -0.83 |
| WE R5 | 12 | continue 24@wide + tipBack 76@cw | -3.10 | -3.11 | -3.11 |
| SP R3 | 11 | shape 94@soft + tipBack 29@cw | -1.90 | -1.92 | -1.92 |
| SP R4 | 9 | oldTurn 21@soft + ortho 3@thin | -0.38 | -0.38 | -0.38 |
| SP R5 | 11 | gap 71@bend + repeatTurn 75@compressed | -2.23 | -2.36 | -2.36 |
| ED R3 | 9 | chordRatio 87@thin + halfBack 48@wide | -7.34 | -7.34 | -7.34 |
| ED R4 | 13 | ortho 77@tight + tipBack 100@ccw | -11.49 | -11.43 | -11.43 |
| ED R5 | 8 | pathMean 77@tight + strength 68@soft | -6.01 | -6.01 | -6.01 |

HalfTurn and halfBack rotate by half the last signed turn or its negative. TipBack uses the negative signed angle from CB to CA. Net is the map-center-to-current heading, pathMean the mean step heading, oldTurn the preceding signed turn. Shape scales forward travel by normalized area; chordRatio uses AC/(AB+BC). Ortho targets the orthocenter.

## Removing one component or shifting a weight

Changes vs control in points. A and B refer to the exact terms above, without reselection. Nearby ranges change one weight by ±2 percentage points within 1–100. These are not confidence intervals.

| Target | A alone | B alone | Nearby combinations |
|---|---:|---:|---:|
| WE R3 | -4.01 | -0.49 | -4.27 to -3.96 |
| WE R4 | -0.49 | -0.48 | -0.98 to -0.69 |
| WE R5 | -0.01 | -2.34 | -3.12 to -2.95 |
| SP R3 | -0.07 | -1.42 | -2.07 to -1.78 |
| SP R4 | +0.24 | -0.53 | -0.93 to +0.07 |
| SP R5 | +0.53 | -3.00 | -2.49 to -2.23 |
| ED R3 | -1.13 | -6.22 | -7.57 to -7.12 |
| ED R4 | -18.63 | +5.60 | -11.78 to -11.08 |
| ED R5 | -6.01 | 0.00 | -6.39 to -5.66 |

## What varied

Only triangle-based center adjustments changed. The frozen forecast supplies the starting center, radius and, for some adjustments, the direction or distance to modify. No other predictor, heatmap, terrain or invalid-zone setting was varied. The baseline can already reflect those inputs. This measures incremental value, not triangle-only prediction from scratch.

Let A, B, C be the last three centers before the reveal. For R3 these are map center, R1 and R2. R4 uses R1–R3 and R5 uses R2–R4. Available travel is the current radius minus the frozen predicted radius. Strength is the previous center shift divided by the previous radius decrease, capped at one.

1. **Angles:** rotate the most recent heading by half the signed turn in either direction, or by the signed tip angle at C or its opposite. Scale by strength.
2. **Lengths:** retain the frozen heading and set travel using strength, its complement (normalized gap), BC/(AB+BC), or AC/(AB+BC).
3. **Area:** normalize area as 4√3 times triangle area divided by the sum of squared sides. Use this shape score or its complement to scale travel, with forward, reverse or baseline headings. For R4/R5 also test adding the change in shape score to strength.
4. **Centers:** aim at the centroid, incenter, circumcenter or orthocenter. Fall back to the frozen center for degenerate triangles.
5. **Mirror:** continue, reverse, repeat or undo the signed turn at previous strength, or reflect the frozen displacement across the latest heading.
6. **Chain / path:** test the overall heading from map center and the mean of unit step directions. Only R4/R5 have an earlier triangle: also test its turn, the difference between turns and their arithmetic mean. R3 is an opening-path test, not evidence of chain memory.

All proposals are constrained to available travel. Add weighted offsets from the control, dividing by the larger of one and the sum of active fractional weights. Preserve the radius. Each family may use shared geometric conditions; standalone comparisons isolate proposal families, not every input feature.

## Search and validation

- Nine targets × six simultaneous runners × 50 generations × 100 evaluations. Each target uses seed 417 + 100 times its zero-based table position + runner index. Workers vary weights and conditions, pair proposals across families and explore new settings. Rule specifications may produce identical calls.
- Require at least five changed development calls, higher overlap and [balanced score](selector-lab.md), no higher mean center error, no more severe misses and no fewer excellent calls. Use control if no rule qualifies. Checkpoints are cumulative leaders. Lock all nine targets, standalone alternatives and sensitivity checks before comparative scoring.
- Same [historical split](long50.md): 408 development calls from 136 matches. World's Edge (WE) and Storm Point (SP) use Hybrid V2 and 59/64 Public S31S1 development matches. E-District (ED) uses Terrain V4 and 13 S31S2 matches. Comparison: 621 calls from 216 other matches, later Public and ALGS on WE/SP plus hand-recorded games on all three. ED has only 15 comparison matches. Check map-specific IDs and rounded opening pairs for overlap. No comparable Broken Moon paths.
- Every call has equal weight. Paired 95% intervals use 5,000 whole-match bootstrap resamples (seed 417). They do not adjust for multiple testing or repeated study of these archives. This is not a prospective blind test. No retraining or deployment.

All 450 generation logs passed the six-by-100 count check, totaling 270,000 evaluations and 259,239 within-target distinct rule specifications. Input and log hashes were verified before comparative scoring. Tests also checked known triangle centers, unchanged radii, containment and invariance of proposals and conditions to replacing target coordinates and removing all non-control forecasts.
