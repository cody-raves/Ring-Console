# Where accurate paths disappear

**The first cut costs 121 of 188 qualifying games. In every one of those 121 games, even keeping the best-scored path in every occupied cell would miss.** No accurate path won its cell, and none was recovered by the raw-score fill. This describes the mechanism, not proof that changing one weight fixes it. A broader spatial list helped historical archive coverage but not consistently at 50.

[Coverage](shortlist-coverage.csv) · [Removal reasons](shortlist-reasons.csv) · [Rank bands and random controls](shortlist-bands.csv) · [Feature contrasts](shortlist-profile.csv) · [Diagnostic code](shortlist_loss.py)

## 1. Trace the actual cuts

One path must put each predicted center within **half the actual ring radius**, including equality. Counts are games with at least one such intact path. These are not blind accuracy except at a single committed pick. Frozen legacy unified stages, not the later current and recursive selectors in the [precision audit](precision.md).

| Cohort | Games | Eligible pool | 50 | 10 | 3 | 1 | Spatial 50 | Spatial 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| World's Edge |93|92|32|12|10|3|39|86|
| Storm Point |87|83|28|6|4|2|36|78|
| E-District |13|13|7|4|2|1|8|13|
| Archive |193|188|67|22|16|6|83|177|
| Public S31 split 2 |49|49|23|8|6|4|24|48|
| ALGS S30 |144|139|44|14|10|2|59|129|
| Pro League |112|109|35|12|9|1|45|101|
| Playoffs |32|30|9|2|1|1|14|28|
| Development Public S31 split 1 |177|172|100|41|28|21|94|158|
| Hand |16|16|7|4|2|2|6|15|

Of 121 first-cut losses, 60 were WE, 55 SP and 6 ED. By target alone, R3 goes 193→193, R4 193→189, R5 189→98. Of 91 R5 losses, 86 had no qualifying cell winner and five had one below the cell quota. Individual hits need not belong to the same sequence. For chains, the top cell winners alone covered 55; filling to 50 rescued 12. Score alone retained 61: the existing spatial rule gained 30 games and lost 24 vs that reference.

## 2. Which candidates are lost?

Across 187 games with both discarded accurate paths and retained inaccurate paths, averaging within each game first, discarded accurate paths ranked 315 places worse on average despite an 11.4 percentile-point advantage in joint support, 8.9 points in average ring support and 6.4 in historical frequency. They were less isolated (fifth-neighbor normalized distance difference −0.0135). Opening fit difference was −17.5 points WE, +9.4 SP and −11.9 ED. These are descriptive contrasts, not independent effects. This comparison includes games where other accurate paths survived.

## 3–5. Geography, objective and budget

| Candidate count | Score only | Keep existing 50 then fill | Spatial rounds | Uniform random expected |
|---|---:|---:|---:|---:|
|50|61|67|83|56.4|
|100|91|100|96|88.3|
|250|127|140|153|133.9|
|500|158|163|177|161.0|

Spatial 50 gained 39 and lost 23 vs existing, paired net +8.3 pp [0.5,16.6]. The effect reversed on development and hand. Spatial 500 retained 177/188 pool opportunities; this does not establish better top-one picks. Raw score first qualifying rank: 61 in 1–50, 30 in 51–100, 36 in 101–250, 31 in 251–500, 30 deeper, five absent.

The original development objective prioritized full-radius chain coverage with a small mean IoU tie-break. That yields 173 archive games at full radius but only 67 at half and six at quarter. It is not simply center-seeking: the retained paths travel 0.630 of available R2-relative displacement on average vs 0.562 pool-wide. Taking the 50 most central paths covers only 12 half-radius games; joint support alone covers 43. Raw score alone retains 12 quarter-radius games vs six for the existing rule. Metric choice changes the tradeoff.

## 6. Separate ring priorities

Top 50 by R3, R4 or R5 support respectively cover 78, 43 or 18 whole chains. Interleaving to 50 covers 60. Union of three top-50 lists (139.3 unique paths on average) covers 87 vs 118 for an equal-size extension of the unified list. No stitching. Test multiple representatives per region against the frozen selector before changing production.

## Protocol

8,192 original draws per game, unchanged cached eligible pools averaging 2,692 in archive. No new generation, fitting or search. Verified hashes, saved stages, top-50 path coordinates, score reconstruction and agreement with previous pool and shortlist metrics. Frozen grids: WE and ED use R5 positions (8×8, quotas 44 and 32 respectively); SP uses the mean of normalized R3–R5 positions (10×10, quota 43). Representatives in descending score, then score fill. Spatial counterfactuals use 12×12 R5 cells in R2-relative travel space, one per occupied cell per pass, score order within a pass. Random expectation uses hypergeometric sampling without replacement. Mean best chain error minimizes maximum normalized error; best chain IoU maximizes minimum overlap. Coverage intervals are paired match bootstrap differences in half-radius coverage vs stage50 (2,000 draws seed 503, NA below ten, no multiplicity correction).

Development, validation archive and hand are separate. Archive is Public S31 split 2 and ALGS S30 Y6 split 2 (PL and Playoffs); no ED ALGS. Public S30 was historical reference only, no frozen lists. Do not add overlapping rows. Archive was previously studied, not fresh confirmation. Source and season confounded. Aggregate data and diagnostics only; private caches required for full replay.
