# World’s Edge: discount inconsistent neighbors during fitting

Private replay modules we_conflict_refit and we_conflict_stress. Weight
disagreement between distinct historical moves near a grid point by
(1 − cosine)/2 and shrink with low support. Discount closest and narrow
features during both leave-one-out fitting and inference. A separate
variant learned interaction coefficients instead. No shared production
changes. Input-label perturbation checked for self-exclusion in each phase.

| Direct discount | Hand mean % | S31 mean % | Mixed mean % | Mixed ≥80 / <30 |
|---|---|---|---|---|
| R3 |67.73 → 67.94|74.97 → 74.89|71.82 → 71.77|126/9 → 122/8|
| R4 |48.73 → 49.76|47.91 → 48.11|46.26 → 46.43|30/96 → 30/94|
| R5 |49.29 → 48.44|48.26 → 48.26|43.95 → 44.02|17/82 → 18/82|

Only R4 merits prospective comparison. Learned interactions missed S31
mean on R4 and lost mixed hits on R3 or hand mean on R5. Groups overlap.
R4 mean gains excluding the largest single improvement: hand +0.77,
S31 +0.10, mixed +0.13 points. Match bootstrap 95% intervals (5000 draws):
hand [0.47,1.68], S31 [−0.04,0.49], mixed [−0.02,0.36]. Exploratory,
not adjusted for repeated trials or related matches.

16/16 noisy replays improved mean on each of hand and S31 (2 px center,
1 px radius SD); these perturbations are not new matches. No clean ≥80
hit changed. Test with blind(pairs) on measured R2/R3 before revealing R4,
in a standalone process only: temporary module overrides are not thread safe.
Do not promote on the basis of these replays.
