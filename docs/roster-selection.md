# Can we select the best next-ring model before reveal?

**Keep the current primary.** Across 579 validation reveals the conditional selector tied the best available call 81 times (14.0%), exactly as often as the primary. Mean IoU fell from 54.27% to 53.83% (difference −0.44 points, paired 95% interval −1.02 to +0.10). Half-radius hits fell from 318 to 305. No predictor was retrained or deployed.

[Results and uncertainty](roster-summary.csv) · [39 model labels and condition splits](roster-models.csv) · [Frozen lookup](roster-lock.json) · [Replay](roster_replay.py) · [Selector](roster_select.py)

## Where specialization showed up

Mean IoU percentages. Leaders are retrospective, among methods available throughout each cell; ties may have identical outputs. The wider hindsight ceiling includes cohort-specific methods. Never use retrospective winners to score a blind pick.

| Map | Ring | Games | Primary | Conditional | Hindsight, ranked pool | Hindsight, full | Leading common method |
|---|---|---:|---:|---:|---:|---:|---|
| World’s Edge |3|93|70.65|70.65|79.40|82.18|Hybrid 1/2|
| |4|93|40.82|40.82|59.67|62.79|Hybrid 1/2|
| |5|93|44.26|43.97|61.61|65.65|Hybrid 2|
| Storm Point |3|87|64.99|64.99|75.78|80.10|Hybrid 1/2|
| |4|87|56.88|57.16|70.58|73.48|Hybrid 1|
| |5|87|50.16|50.27|66.66|69.15|Hybrid 3|
| E-District |3|13|64.23|52.20|77.61|79.50|Local V5|
| |4|13|37.19|34.20|50.41|53.59|Terrain V3|
| |5|13|50.47|45.35|67.62|68.14|Terrain V4|

R3 had the strongest baseline. World’s Edge R4 had the most headroom (+21.97 points). On WE R5 after a tight incoming pull H3 averaged 45.82 vs H2 44.08 (41); otherwise 42.51 vs 44.41 (52). SP tight R5 was tied at 57.03 (48). These are discovery observations, not a validated switch rule.

## Selection and limits

- The development lookup chose Hybrid 1 for R3–4 and Hybrid 3 for R5 on both WE and SP. ED chose continue-pull, Terrain V1 and terrainFirst respectively. The four conditions changed just 3/579 validation choices, all ED R5. The rule behaved almost like a fixed ranking; this tests that rule, not all possible switching. ED's deployment model could not compete for development rank because it used development games; ED explains most of the pooled drop.
- Full-roster consensus averaged 47.77%. Perfect retrospective selection within the ranked pool reached 68.63%; across the wider roster 71.81% (82.28% actual coverage, 481 half-radius hits). The 17.54-point gap from primary is not a forecast of recoverable improvement.
- Public S31S2 primary → conditional: 52.59 → 50.52; ALGS 54.85 → 54.96. Older hand replay 52.94 → 51.86, ceiling 75.88. Recent locked calls 59.05 → 61.19, ceiling 72.16; 8/12 half-radius hits both ways. No conditional switches on these four games. Do not promote on that result.

## How the test works

- 177 Public S31 Split 1 development games (531 calls); separate validation: 49 Public S31 Split 2 games plus 144 ALGS S30 games (112 Pro League, 32 Playoffs). No ED ALGS. Mode and season are confounded. Each game contributes one observation per target, with real previous circles, not recursive estimates. No R6.
- Separate diagnostics: 81 available hand reveals in 36 games and 12 locked calls across four more recent games. The new selector is retrospective even there. No missing outcomes imputed. Prior studies have examined these sets. Historical hand results can include development influences, e.g. Cenote Cave contributed a size ratio. This is not independent prospective proof.
- Current primary = Hybrid 2 or ED Terrain V4. Fixed = best development mean IoU among eligible choices by map and ring. Conditional = fixed scores plus the average of four condition-specific adjustments. For each condition, adjust by the development difference from the model's overall mean, multiplied by n/(n+20) to limit small samples. Equal scores use alphabetical order. No model weights changed. Only development outcomes set this lookup. The saved lookup is checked before evaluating.
- Inputs: prior movement ≥90% of radius reduction; turn ≥90° from previous movement (map center to R1 supplies first axis); mountain pressure on ≥20% of 15 forward probes at 50/75/100% travel and 0, ±15, ±30°; current center beyond 338.75 px from midpoint. Opposite cases use the complementary bucket. Subgroups overlap; do not add their counts.
- Consensus: pick the offered circle with highest average IoU to distinct offered circles (deduplicated at five decimals). No outcomes. Top = best possible IoU within the development-ranked pool. Oracle = highest IoU among all eligible forecasts after reveal. Neither is achievable accuracy or the ceiling of the game. Coverage and hits for these picks use the IoU winner, not separate maxima.
- Summary CSV: ring 0 pools rings, all pools maps, validation pools S31S2 and ALGS. Main/fixed/sel/consensus/top/oracle give mean IoU percentages. Coverage = fraction of actual area covered (%); Hits = count within half actual radius; Best = number tying the full oracle within 1e−8. Changes count model-name switches from fixed, not necessarily different circles. MainLo/Hi and fixedLo/Hi: 95% paired bootstrap intervals for conditional minus comparator, in points, resampling matches 5,000 times. Descriptive; no adjustment for multiple checks.
- Model CSV: one row per model, cohort, map, target and condition. Use flag=all for unconditional performance. bestShare splits one win across tied best models. selected/fixed are counts. Very small cells are exploratory.

## Eligibility

Scope: frozen next-ring methods in the hand and live comparison, sector benchmark and compatible forecast variants. Full-roster comparisons include models without a clean development score; only the development-ranked selectors require that score. The live replay only uses calls actually locked. Comparisons across cohorts therefore have different ceilings.

- WE/SP: geometry, anchor, pair/gap, terrain, triangle/mesh and soft variants, Local and Hybrids; WE-specific R4 and R4–5 challenges, Hybrid 3 R5 and WE Hybrid 4 R5. Field Grid excluded on Public; Transfer Grid only on hand/live. Public/hand priority, behavior and backward variants evaluated on ALGS only because of their reference sets. Fixed historical votes use the project's split-specific banks, not target labels.
- ED: geometry, continuation, center, adaptive and terrain variants. V3 excludes hand data from evaluation because it used hand examples; V4 and R3 Local V5 exclude development scoring because they used S31S1. V5 also depends on V3. R4 Gap V6 relies on V3 and includes S31S2 counts, so no clean evaluation here. No invented predictions. ED V2 substitutes for V4 in development reporting only.
- Excludes runtime-fit fields and their derivatives, unrelated experimental training snapshots without a verified disjoint replay protocol, and sequence-only models. This is not a test of every saved training run.

Run the replay then selector scripts with runpy.run_path from the private replay root using a fresh roster-switch-v1 cache. Requires local replay modules, maps, historical snapshots and locks. Published files contain aggregate results and selection scores, not raw gameplay.
