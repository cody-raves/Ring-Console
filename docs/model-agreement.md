# Can model agreement flag a stronger call before reveal?

**Yes for the next R4 and R5 in historical ALGS; not for a whole sequence at R2.** This is a confidence indicator, not an accuracy gain from changing the predictor. Frozen Hybrid 2 is scored in both groups. No selection, blending, training, generation or model changes.

[All group scores](model-agreement.csv) · [Contrasts and intervals](agreement-contrasts.csv) · [Replay code](model_agreement.py)

## 1. Agreement

Before each reveal, call the trio close if the widest separation among Hybrid 2, Local and Field Grid is at most one quarter of Hybrid 2's predicted radius. The motivating live WE game had spreads 14.6%, 9.6%, 17.1% at R3–5. The rule was devised after that game; it is excluded from evaluation.

| ALGS S30 | Close / apart n | Mean IoU close / apart | Center within half radius close / apart | IoU difference, points [95%] |
|---|---:|---:|---:|---:|
| R3 |83 / 61|69.9 / 64.3%|80.7 / 70.5%|+5.5 [−1.2,12.3]|
| R4 |63 / 81|60.0 / 40.9%|63.5 / 34.6%|+19.1 [10.5,27.3]|
| R5 |36 / 108|59.8 / 43.7%|55.6 / 36.1%|+16.1 [6.4,25.3]|
| R2-only path |83 / 61|37.1 / 37.7%|3.6 / 8.2% all three|−0.5 [−6.8,5.7]|

Even among close R5 calls, 16/36 missed the half-radius criterion. In a follow-up restricted to cases where Hybrid and Local already agreed, adding the Field Grid agreement requirement separated R4 by 18.7 and R5 by 17.2 IoU points. Models share inputs and history; these are not independent votes.

| Close minus apart, IoU points | R3 | R4 | R5 |
|---|---:|---:|---:|
| WE ALGS trio (73) |+9.8|+18.6|+9.1|
| SP ALGS trio (71) |+2.6|+13.4|+18.9|
| Public S31 split 1 development, regional families |+9.6|+8.0|+13.1|
| Public S31 split 2 validation, regional families |+3.9|+5.0|+5.4|

WE R5 has only 12 close cases; its interval crosses zero. Hand trio comparisons reversed at R4 and R5 (only three close each). [Field Grid includes Public data](terrain-sweep.md), so no Public trio estimate. Regional agreement = Hybrid 2 and Local on WE/SP, Terrain V4 with V1 and V2 on ED. All three Public validation intervals include zero. ED has no ALGS and only 2, 1, 2 close calls among 13 games at each target.

## 2–5. Other checks across the 193-game archive

- **Disagreement:** When original and primary centers were at least one predicted primary radius apart, the primary won on IoU 10/12, 34/51 and 22/25 times (R3–5). Mean gains over original were 42.1, 20.0 and 29.7 points. This does not mean the primary is accurate: R4 mean IoU was only 46.2%.
- **Geography:** When the known parent center was farther than a quarter panel width from map midpoint, mean IoU was higher by 8.0, 2.2 and 8.3 points. Strongest quadrant changed from SW to SE to NW. Location, map and mode mix can confound these comparisons.
- **Density:** At least five same-map S30 Public parent centers within one observed parent radius gave no R3 contrast (all 193 dense). Dense minus sparse was −7.4 and −2.7 points at R4 and R5; both intervals include zero.
- **Stability:** Updated call within a quarter predicted radius of the earlier R2-only call: R4 43/193 stable, −2.8 points vs shifted. Only 3/193 stable R5 calls, all ≥80% IoU. Interesting but too few to rely on.

## Reading the audit

Season 30 Public supplies reference density only. Public S31 split 1 development (177) is descriptive, including models familiar with development. Validation archive = 49 Public S31 split 2 plus 144 ALGS S30 Y6 split 2 (PL and Playoffs). Previously studied, not pristine; source and season are confounded. Hand separate; stability only where a frozen sequence exists. No pooling Field Grid into archive. Missing comparisons are unavailable, not zero. Small hand alignment differences allowed below 1 px; other R3 recursive and updated calls agree within 0.01 px.

Each R3/R4/R5 uses actual history only through the preceding reveal. Chain uses R2 flags only, arithmetic mean recursive IoU, and all-three thresholds. Primary = Hybrid 2 or ED Terrain V4. Original = archived pair geometry or ED primary geometry. CSV scores are fractions; gain/wins/losses versus original, ties within 1e−8. Contrasts are primary mean IoU in first group minus second, not paired model gains. Intervals: independent match bootstrap within groups, 3,000 draws seed 351, omitted if either group below ten. Many exploratory comparisons, no multiplicity correction. Do not sum overlapping cohorts.

Private replay root required. Uses existing development calls if cached, otherwise runs frozen inference. Verified six recursive locks and all twelve map/pooled archive ring means against the prior precision audit. Only aggregate findings published. Next check: log trio spread before each live reveal, including misses and disagreements, without changing the selected model.
