# How far will R4 and R5 move?

Using observed history up to the parent, the combined distance estimate cut mean absolute error by **4.6% for R4 and 7.6% for R5** versus a map-and-ring median in 193 historical validation games. Storm Point R5 was the clearest result. This does not establish better centers or overlap: no heading was chosen. Frozen models, generation and shortlists unchanged.

[Every map and split](travel-distance.csv) · [Offline calculation](travel_distance.py) · [Reference counts and hashes](travel-reference.json) · [Prior edge analysis](edge-chain.md)

## Validation: distance error (1355-panel px, lower is better)

| Map | Games | R4 frozen / median / combined | R5 frozen / median / combined |
|---|---:|---:|---:|
| World's Edge |93|10.40 / 8.80 / 8.38|6.03 / 4.27 / 4.34|
| Storm Point |87|8.67 / 7.30 / 6.96|4.70 / 3.71 / 2.99|
| E-District |13|20.71 / 7.02 / 6.80|14.94 / 5.98 / 5.63|
| All |193|10.32 / 8.00 / 7.64|6.03 / 4.13 / 3.82|

Frozen = length of saved Hybrid 2 displacement (WE/SP) or Terrain V4 (ED). Those forecasts target centers; shrinking toward the parent can be useful with uncertain direction. Even the simple median beat their implied travel lengths. Combined still overshot by 5.39 px R4 and 1.31 px R5 on average. Paired improvements vs median: R4 0.37 px [0.003, 0.74], R5 0.31 [0.06, 0.56]. SP R5 improved 0.71 [0.31, 1.10]; other map-specific combined intervals crossed zero. No ED ALGS games.

| Archive comparison | R4 MAE | R5 MAE |
|---|---:|---:|
| Last edge only (L) |7.69|3.84|
| Edge history (E) |7.69|3.75|
| Terrain (T) |8.19|4.09|
| Budget (B) |7.53|3.96|
| E + T |7.79|3.73|
| E + B |7.52|3.81|
| T + B |7.80|3.95|
| E + T + B |7.64|3.82|

L was added after the first comparison as an exploratory control. Two consecutive edges added almost nothing over L at R4 and saved 0.094 px at R5 (only 0.007 on SP). Terrain alone worsened R4. Budget alone nearly matched E+B at R4. The lowest errors here are descriptive, not new model choices. Edge probability Brier scores (lower better) improved from median-reference frequencies 0.259/0.239 to 0.244/0.198 combined.

## Separation and replication

| Split | N | Combined R4 / R5 MAE | Gain vs median R4 / R5 |
|---|---:|---:|---:|
| Public S31 split 1 development |177|5.49 / 3.70|0.23 / 0.04|
| Public S31 split 2 validation |49|7.61 / 4.27|0.58 / 0.46|
| ALGS S30 Y6 split 2 validation |144|7.65 / 3.67|0.30 / 0.26|

Development and each source separately have intervals spanning zero for both gains. Edge history alone worsened development R5 by 0.11 px. Archive pools only the two validation sources, previously studied, not fresh confirmation. Season and mode are confounded. CSV also separates Pro League, Playoffs and hand captures (29 R4, 16 R5). No saved frozen comparison for development. Public S30 splits 1 and 2 are reference only (ED split 2 only), never scored against themselves. The motivating live game is excluded.

## Method

For each map and target independently, predict scalar travel as a fraction of half the observed parent radius (expected room), then multiply back to pixels. Use median reference travel fraction clipped to [0,1], or the median among the nearest 20 references including ties. Standardize on reference only, average squared differences within each feature group then sum groups. No parameter search. Edge probability = fraction of those references traveling ≥90% of actual radius difference. Target radius used only for labels, not query features.

- E: last step reached 90% of available travel, and both prior steps did. L keeps only the first indicator.
- T: fraction blocked on 180 evenly spaced rays at 25/50/75/100% of expected room, using fixed mountain masks. No target bearing, invalid zones or future terrain labels. Masks are proxies, not season-specific.
- B: expected room, unused previous and cumulative R2-to-parent net movement allowances divided by room, plus net displacement as a fraction of cumulative allowance. Slack describes geometry, not transferable game currency.

CSV gains are comparison MAE minus rule MAE; positive is better. Bias = predicted minus observed. MAE fraction divides absolute pixel error by expected room. Paired within-row match bootstrap 95% intervals (4,000 resamples, seed 413, omitted below ten); no multiple-testing adjustment. NA also denotes unavailable controls. Run via Python runpy.run_path with run_name='__main__' in the private replay root. Only aggregate outputs published.
