# Can five pre-reveal warnings choose among primary, center and continue-pull?

**No reliable improvement.** Keep the frozen primary. On low calls the five-vote selector lost 2.66 mean IoU points on Public validation (95% interval −5.63 to +0.49) and 3.58 on ALGS (−6.04 to −1.10). Neither the joint vote nor any one-signal rule beat primary across either evaluation cohort overall.

[Full comparisons](five-low.csv) · [Flag present vs absent](five-low-types.csv) · [Frozen votes](five-low-lock.json) · [Anonymous inputs](five-low-input.csv) · [Scoring](five_low.py) · [Private exporter](five_low_export.py)

## Why it failed

The development table kept primary on R3/R4 by majority vote. On R5 it never chose primary: center 5 times and continuation 18 times on Public, 19 and 93 on ALGS. R5 gained 2.11 points in development but lost **7.18** on validation and **8.19** on ALGS. Against the simpler ring-only rule (primary, primary, pull), the vote changed overall overlap by −0.81 and +0.30 respectively.

Picking the highest-IoU method after reveal would score 59.47 on Public and 60.53 on ALGS. This is a ceiling, not a forecast. Counting ties as correct, the vote picked a best method on 26/62 and 100/256 versus 28/62 and 117/256 always using primary. All results below are percent IoU on **low calls only**. Columns for individual signals score the rule on both flagged and unflagged cases, not just the flagged subset.

| Source | Low calls | Primary | Direction | Distance | Reversal | Terrain | Dispersion | Vote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 194 | 44.23 | 44.83 | 44.85 | 46.0 | 45.89 | 44.99 | 45.2 |
| public | 62 | 49.98 | 48.12 | 46.41 | 47.75 | 47.48 | 48.1 | 47.32 |
| PL | 195 | 48.84 | 45.76 | 45.76 | 46.82 | 46.58 | 46.71 | 46.16 |
| Playoffs | 61 | 47.78 | 41.35 | 41.05 | 41.36 | 40.52 | 42.35 | 41.34 |
| ALGS | 256 | 48.59 | 44.71 | 44.63 | 45.52 | 45.14 | 45.67 | 45.01 |

## What the warnings did identify

Overlapping flags from four frozen peers (WE/SP Hybrid 2, Local, App, Hybrid 1; ED Terrain V4, V1, V2, V3). No winner or realized turn is available to the rule.

1. **Direction:** maximum pairwise heading separation ≥90° among moves ≥0.15 forecast radii. ALGS reversals (>90° from the last observed move) were 58.43% flagged vs 31.74% otherwise. Public: 45.45% vs 37.50%. Pull lagged primary in both flagged groups.
2. **Distance:** at least two such moves, headings within 45°, range of all four travel distances ≥0.30 radii. Center beat primary 40.18 to 32.23 on 31 ALGS flags, but lost 43.28 to 53.43 on 16 Public flags. Not a transferable switch.
3. **Reversal risk:** last two observed pulls each used ≥90% of available radius difference. R3 lacks two pulls and never flags. Restricting to R4/R5, Public reversed on 7/9 flagged vs 10/32 otherwise, ALGS on 31/81 vs 48/112. No consistent prediction.
4. **Terrain ambiguity:** sample 16 bearings at 85% travel; test center and 32 points at half and 90% radius with frozen terrain and available invalid-zone masks (ED terrain only). Require two viable headings ≥90° apart, not all viable. Viable = open center, ≥65% open samples, within 10 points of best. ALGS primary IoU fell to 44.30 from 53.16; Public 49.42 vs 51.00. No general baseline advantage.
5. **Consensus failure proxy:** median pairwise separation ≥0.5 forecast radii. Actual failure is unknowable pre-reveal. All three choices scored below 30% IoU on 6.67% flagged vs 8.43% unflagged ALGS calls and 0% vs 6.82% Public. Wide spread did not reliably warn that all three would fail. This does not test every model or prove inherent unpredictability.

## Map × ring × split

Dev = Public S31 split 1 (177 games); public = separate S31 split 2 validation (49). PL and Playoffs = ALGS S30 Pro League (112) and Playoffs (32); ALGS repeats their combined transfer result. No ED ALGS. No Public S30 evaluation: reference data only. Mode and season are confounded. Small cells are descriptive. Delta in percentage points.

| Split | Map | Ring | Low n | Primary | Center | Pull | Vote | Δ vs primary |
|---|---|---|---:|---:|---:|---:|---:|---:|
| dev | WE | R3 | 8 | 55.91 | 60.06 | 34.48 | 55.91 | 0.0 |
| dev | WE | R4 | 3 | 45.37 | 32.29 | 17.81 | 45.37 | 0.0 |
| dev | WE | R5 | 21 | 29.15 | 32.66 | 31.4 | 32.57 | 3.42 |
| dev | SP | R3 | 15 | 52.35 | 41.26 | 38.16 | 52.35 | 0.0 |
| dev | SP | R4 | 3 | 61.35 | 29.68 | 18.85 | 61.35 | 0.0 |
| dev | SP | R5 | 22 | 31.98 | 30.55 | 30.21 | 31.46 | -0.51 |
| dev | ED | R3 | 40 | 61.37 | 47.53 | 58.74 | 61.37 | 0.0 |
| dev | ED | R4 | 36 | 44.02 | 31.42 | 31.56 | 44.02 | 0.0 |
| dev | ED | R5 | 46 | 36.38 | 33.98 | 38.71 | 39.15 | 2.77 |
| public | WE | R3 | 6 | 76.42 | 55.14 | 34.74 | 76.42 | 0.0 |
| public | WE | R4 | 3 | 16.33 | 44.7 | 36.58 | 16.33 | 0.0 |
| public | WE | R5 | 9 | 35.79 | 32.9 | 31.07 | 24.94 | -10.85 |
| public | SP | R3 | 4 | 63.91 | 56.26 | 42.6 | 63.91 | 0.0 |
| public | SP | R4 | 4 | 55.72 | 38.56 | 61.28 | 55.72 | 0.0 |
| public | SP | R5 | 3 | 37.96 | 42.89 | 33.05 | 34.79 | -3.17 |
| public | ED | R3 | 11 | 61.28 | 53.21 | 47.5 | 61.28 | 0.0 |
| public | ED | R4 | 11 | 40.12 | 32.94 | 25.21 | 40.12 | 0.0 |
| public | ED | R5 | 11 | 51.03 | 42.91 | 45.76 | 45.76 | -5.27 |
| PL | WE | R3 | 30 | 69.4 | 56.36 | 43.45 | 69.4 | 0.0 |
| PL | WE | R4 | 35 | 35.4 | 35.24 | 31.05 | 35.4 | 0.0 |
| PL | WE | R5 | 51 | 40.91 | 33.96 | 34.9 | 36.31 | -4.6 |
| PL | SP | R3 | 19 | 64.56 | 34.96 | 48.79 | 64.56 | 0.0 |
| PL | SP | R4 | 25 | 56.08 | 32.01 | 36.56 | 56.08 | 0.0 |
| PL | SP | R5 | 35 | 42.53 | 34.97 | 34.09 | 34.26 | -8.26 |
| Playoffs | WE | R3 | 7 | 50.05 | 52.39 | 44.11 | 50.05 | 0.0 |
| Playoffs | WE | R4 | 10 | 42.61 | 42.44 | 20.21 | 42.61 | 0.0 |
| Playoffs | WE | R5 | 12 | 52.09 | 36.75 | 29.45 | 30.07 | -22.02 |
| Playoffs | SP | R3 | 7 | 53.15 | 34.74 | 57.71 | 53.15 | 0.0 |
| Playoffs | SP | R4 | 11 | 41.41 | 34.96 | 29.2 | 41.41 | 0.0 |
| Playoffs | SP | R5 | 14 | 48.96 | 31.55 | 40.36 | 39.77 | -9.2 |
| ALGS | WE | R3 | 37 | 65.74 | 55.61 | 43.58 | 65.74 | 0.0 |
| ALGS | WE | R4 | 45 | 37.01 | 36.84 | 28.64 | 37.01 | 0.0 |
| ALGS | WE | R5 | 63 | 43.04 | 34.49 | 33.86 | 35.12 | -7.92 |
| ALGS | SP | R3 | 26 | 61.49 | 34.9 | 51.19 | 61.49 | 0.0 |
| ALGS | SP | R4 | 36 | 51.59 | 32.91 | 34.31 | 51.59 | 0.0 |
| ALGS | SP | R5 | 49 | 44.37 | 33.99 | 35.88 | 35.84 | -8.53 |

## Protocol and limits

Use the [previous cohort and definitions](low-pull.md): 1,110 targets, 512 low (≤1 point), including 194 development, 62 Public validation and 256 ALGS. Agreement mode for Public, trio for ALGS. No live, hand, recursive-only or missing reveals in the test. Primary = Hybrid 2 for WE/SP and Terrain V4 for ED. Center holds the previous center; continue-pull repeats observed movement with the existing gap clamp. Same forecast radius for all. No predictor, mask, generation or confidence changes.

For each ring and each flag state, pool development maps and pick highest mean IoU with at least 10 examples, else primary. Each flag casts one vote. Three votes required, else primary. Picks use only ring and five binary flags. Development results are in-sample; locked before evaluating this selector, but these historical archives were previously examined. No retuning. Each call weighted equally; paired percentile intervals resample whole games 4,000 times (seed 915, minimum 10 games; omitted for unchanged rules). No multiple-testing correction. Flag associations can reflect map/ring mix.

Run python docs/five_low.py with NumPy to verify the development lock and reproduce both summary CSVs. The optional exporter requires the private replay snapshot and prior low-pull inputs. The input's reversed column and three score columns are outcomes, never selector inputs at prediction time. CSV oracle = best realized choice; all_under_30 and reversed_pct are percentages.
