# World's Edge: independent phase audit

Research replay only. No change to production. Each call uses the two most recent
measured circles. The 79 S31 sequences are included in the 306 mixed replays;
older folds use a compact earlier-data estimator, including leave-one-out on
S30 split 1. These are retrospective comparisons, not a blind deployment test.

| Phase | Hand mean (n) | S31 mean | Mixed mean | Mixed ≥80 / <30 | True heading* | True distance* |
|---|---:|---:|---:|---:|---:|---:|
| R3 |67.73 (9)|74.97|71.82|126 / 9|88.49|73.14|
| R4 |48.73 (9)|47.91|46.26|30 / 96|77.79|47.57|
| R5 |49.29 (6)|48.26|43.95|17 / 82|72.18|46.44|

Means are circle intersection over union in percent. *Post-reveal substitutions
of one component only, keeping radius and the other component fixed; not
achievable forecast claims. Prioritize direction on R3, joint travel and
direction on R4 and R5. No R6 endpoints used.

## First tests

- Alpha: reflecting the approach around the R2 radial axis lost five mixed hits.
  Separately, following center to R1 at baseline travel gave 58.40% mixed;
  following R1 to R2 gave 58.51%. Adding a quarter-strength center-to-R1 unit
  vector to the forecast heading improved hand mean to 69.39%, but fell to
  74.56% S31 and 71.23% mixed. Do not apply this globally.
- Bravo: radial transport of historical R4 headings scored 48.73% hand,
  47.88% S31 and 46.25% mixed. Reject.
- Charlie: rotational correction scored 49.24% hand, 48.42% S31 and 43.98%
  mixed. One more mixed hit and one fewer severe miss, but lost on development
  and hand mean. Retain the existing profile.

Run we_phase_audit, alpha_we3, we_origin_control, bravo_we4 and charlie_we5
as modules under ring-console/tools in the private replay environment.
Origin control columns: reference, then forward, reverse, +0.25 and -0.25
heading blends for each of center to R1 and R1 to R2.
