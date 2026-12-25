# Blind next-ring predictions versus two simple baselines

Across 42 revealed calls from 17 matches, the frozen primary averaged **58.22% IoU**, ahead of staying centered by **21.09 points** and continuing the pull by **11.79 points**. It beat continue-pull on 28 of 42 individual calls. The predicted center landed within half the revealed radius 27 times, versus 7 for center and 16 for continue-pull.

## Did high confidence identify an advantage?

Yes in this small sample: **5/5** high calls beat both baselines on measured IoU. All five were half-radius hits, versus zero for center and three for continue-pull. But the five came from only **three matches**, none on World's Edge. Two R4 margins over continuation were just 0.79 and 3.17 points; small screenshot measurement differences could change close rankings. The biggest win was SP2 R5 (69.03% vs 7.75%). Dropping SP2 entirely reduces the high-confidence advantage over continuation from 22.23 to 5.37 points.

| Map | Ring | Calls | Primary | Center | Continue | vs center (pp) | vs continue (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| all | R3 | 1 | 91.63% | 29.83% | 79.47% | 61.80 | 12.15 |
| all | R4 | 3 | 69.33% | 30.17% | 56.76% | 39.17 | 12.58 |
| all | R5 | 1 | 69.03% | 25.22% | 7.75% | 43.81 | 61.27 |
| all | all | 5 | 73.73% | 29.11% | 51.50% | 44.62 | 22.23 |
| SP | R3 | 1 | 91.63% | 29.83% | 79.47% | 61.80 | 12.15 |
| SP | R4 | 2 | 63.05% | 33.06% | 45.77% | 29.99 | 17.28 |
| SP | R5 | 1 | 69.03% | 25.22% | 7.75% | 43.81 | 61.27 |
| SP | all | 4 | 71.69% | 30.29% | 44.69% | 41.40 | 27.00 |
| ED | R4 | 1 | 81.91% | 24.38% | 78.74% | 57.53 | 3.17 |
| ED | all | 1 | 81.91% | 24.38% | 78.74% | 57.53 | 3.17 |

The five other pre-labeled calls (low or medium) averaged **41.77%** vs 34.62% center and **53.47%** continue-pull. R4 was an exception: the one low call beat continuation by 48.73 points. The other 32 calls had no advance label and are not low confidence. This is exploratory evidence, not a probability calibration or a tested rule for switching models. Map and ring mixes differ; repeated rings from one match are correlated.

## All eligible calls

| Map | Ring | Calls | Primary | Center | Continue | vs center (pp) | vs continue (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| all | R3 | 16 | 70.18% | 47.23% | 59.41% | 22.94 | 10.77 |
| all | R4 | 15 | 55.55% | 28.45% | 40.64% | 27.10 | 14.91 |
| all | R5 | 11 | 44.48% | 34.28% | 35.44% | 10.20 | 9.04 |
| all | all | 42 | 58.22% | 37.13% | 46.43% | 21.09 | 11.79 |
| WE | R3 | 4 | 67.84% | 60.12% | 43.95% | 7.72 | 23.89 |
| WE | R4 | 4 | 56.74% | 27.91% | 35.44% | 28.83 | 21.30 |
| WE | R5 | 3 | 41.35% | 37.03% | 25.95% | 4.32 | 15.40 |
| WE | all | 11 | 56.58% | 42.11% | 35.95% | 14.47 | 20.63 |
| SP | R3 | 4 | 63.62% | 32.91% | 67.80% | 30.71 | -4.19 |
| SP | R4 | 4 | 67.22% | 29.70% | 34.55% | 37.52 | 32.67 |
| SP | R5 | 3 | 43.43% | 26.75% | 34.82% | 16.67 | 8.60 |
| SP | all | 11 | 59.42% | 30.06% | 46.72% | 29.36 | 12.70 |
| ED | R3 | 8 | 74.63% | 47.95% | 62.95% | 26.67 | 11.68 |
| ED | R4 | 7 | 48.20% | 28.04% | 47.10% | 20.16 | 1.11 |
| ED | R5 | 5 | 47.00% | 37.15% | 41.50% | 9.84 | 5.50 |
| ED | all | 20 | 58.47% | 38.28% | 52.04% | 20.19 | 6.43 |

Storm Point R4 had the largest advantage over continuation. Storm Point R3 favored continuation; E-District R4 was close despite the Boardwalk hit. Dropping any one match leaves the pooled advantage over continuation between 7.7 and 13.6 points. These are sensitivity checks, not confidence intervals.

## Protocol and reproduction

- Same blind cohort as the preceding scorecard: 16 recent calls, 10 earlier fresh-vector locks and 16 earlier prospective or timestamped provisional calls. One next-ring call per match and target: Hybrid 2 on WE/SP, Terrain V4 on ED, including earlier locks where this was a challenger. No hindsight winner selection. Excludes recursive paths, retrospective-only rows, missing reveals (including both recent R5 closures), older methods without a comparable call, and all historical development/validation and ALGS replay data. No confidence backfill. No fitting or model changes.
- Baselines are deterministic reconstructions using only the two previous rings as recorded at prediction time and the frozen predicted radius, not the actual radius. Center stays at the parent center. Continue repeats the last displacement, clamped to available travel with the existing gap buffer from [vision.py at 03ef07a](../ring-console/ring_console/vision.py) (not always a full edge pull). Both are scored against the same measured circle. IoU = intersection area / union area; each call weighted equally. Differences computed before rounding.
- [Relative geometry](blind-offsets.csv) uses anonymous match keys, parent at (0,0), 1355-panel pixels, x right and y down. Run `python docs/blind_baselines.py` from the repo root to reproduce the [breakdown](blind-baselines.csv), including half-radius counts and unlabeled rows. Groups overlap; don't add subtotals. [Scorer](blind_baselines.py) uses only the standard library. The [optional extractor](blind_extract.py) requires the original private replay snapshot and runs from its parent. It checks saved IoUs and available continuation coordinates. No screenshots or player IDs included.
- Keep [historical validation](confidence-four.md) separate. Future checks should preserve advance tiers, collect WE labels and test the same comparison on new matches.
