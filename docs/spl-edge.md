# Placement points and reverse ring travel: six read-only checks

**World's Edge R5 stands out for SPL tag zero. Storm Point shows a close aggregate match to a map-dependent travel floor. Neither is a verified generator or an improvement in blind prediction.** No training, search, parameter fitting, new candidates or selector changes.

[Spatial comparisons](spl-audit-spl.csv) · [Distance distributions](spl-audit-edge.csv) · [Within-shortlist comparisons](spl-audit-rank.csv) · [Six-map inventory](spl-audit-maps.csv) · [Diagnostic functions](spl_edge.py)

## 1. Three accessible random-center helpers

For uniform U on [0,1], unit maximum and minimum argument m, the reconstructed radial quantiles are linear m+(1−m)U, edge m+(1−m)√U and distributed √(m+(1−m)U). The last has a minimum **distance** of √m, not m. With m=0 the last two coincide: 19% reach 90% of maximum vs 10% linear. At m=0.5, the shares are 36%, 38% and 20% respectively (edge, distributed, linear). The helper name alone cannot explain the data.

## 2. Minimum deviation and map controls

We tested m=0, m=0.5 and a first-attempt reverse expansion hypothesis. For each observed smaller ring, m = clamp((distance of smaller center to map midpoint + larger radius − inner)/(outer − inner),0,1) in world units. WE uses 30k/45k, SP 35k/45k, ED defaults 30k/40k. Also test 30k/40k on all maps. Assume centered map widths 90,112 / 102,400 / 86,016 respectively; the real start center need not be the midpoint. Target R3 denotes observed R2→3 travel, conditioning backward on R3. Not usable as a forward call.

| Archive share traveling ≥90% of radius difference | Actual | Linear map | Edge map | Distributed map | Distributed default |
|---|---:|---:|---:|---:|---:|
| R2 | 92.2% | 85.8% | 89.5% | 90.8% | 96.0% |
| R3 | 60.6% | 46.5% | 56.3% | 58.6% | 69.0% |
| R4 | 48.7% | 31.2% | 41.5% | 43.2% | 54.5% |
| R5 | 39.9% | 22.5% | 32.5% | 33.4% | 43.5% |

Storm Point actual vs distributed map R2/R3/R4/R5: 94.3/73.6/55.2/47.1% vs 93.7/74.1/55.3/43.1%. R4 pooled agreement masks Public 31.3% vs 52.1% expected and ALGS 60.6% vs 56.0%. WE R5 was 36.6% vs 25.8%; ED 15.4% vs 22.4%. The map floor is not universal: observed travel missed the distributed minimum by >3 px in 6.2/7.8/6.7/1.6% of R2–5 archive transitions. We did not simulate retries, overrides or terrain rejection.

R3 observed vs distributed map by Public S30 split 1, S30 split 2, S31 split 1, S31 split 2: 62.0/59.7%, 59.3/54.9%, 65.0/60.0%, 59.2/57.2%. ALGS: 61.1/59.1%. The edge CSV uses fractions and 1,000 midpoint quantiles per match. Forced = m equals one. Intervals cover actual minus expected high-travel rate, not uncertainty about the formula itself.

## 3. SPL placement and frozen shortlist diagnosis

Candidate SPL layout: one header byte, then XYZ float32 and one uninterpreted byte per record. Tag zero is not a verified validity flag. XY only. WE/SP use the [entity registration](e-district.md); ED assumes a centered 86,016-unit extent with inverted Y. No elevation, historical map revisions or exact server checks. Tag zero was previously explored on ED, so this is not independent confirmation.

| Archive R5 | n | Mean distance to zero tag, actual / matched (px) | Advantage [95%] | Hit closer than miss, zero / all |
|---|---:|---:|---:|---:|
| World's Edge | 93 | 2.49 / 6.29 | +3.80 [3.04, 4.62] | 68.9% / 50.6% |
| Storm Point | 87 | 7.53 / 7.53 | +0.00 [−0.57, 0.59] | 55.9% / 51.2% |
| E-District | 13 | 4.03 / 5.67 | +1.64 [0.14, 3.54] | 62.3% / 51.3% |

Rotate each observed step through 359 other integer bearings around the prior center (R1 around map midpoint), keeping its length. Compare all rotations and the nearest 36 by terrain profile: absolute radial-position difference /100, center-blockage mismatch ×100, plus 10 times each absolute mountain-share difference on 24 bearings at half/full radius. Off-grid blocked. Positive gap = actual closer. Density counts samples within 5 px. Real travel is used; controls are not legal-game simulations.

WE zero-tag R5 advantage persisted across Public S30 splits (+2.51/+3.75 px), S31 splits (+3.21/+3.93), ALGS Pro League (+3.68) and Playoffs (+4.16). Archive R1–5 WE gaps were −0.89, +1.78, −0.53, +0.57, +3.80 px. For all tags combined WE R5 gap was only +0.02. Only 19.4% of WE R5 centers fell within 1 px of tag zero: association, not exact snapping.

Exploratory follow-up after seeing spatial results: in each frozen list with both hits and misses, compare every hit to every miss by nearest-point distance, half credit for ties, then average matches equally. Hit = candidate center inside observed disk. Comparable R5 lists: WE 86/93, SP 77/87, ED 13/13. WE zero-tag probability 68.85% [65.24,72.17], Public 73.93%, ALGS 67.31%. This is **not top-one accuracy**. Geography, local density and existing list construction can confound it. No choice was changed.

## 4. Overrides versus conventional markers

On the inspected base exports, Kings Canyon had three separately named overrides with selection radius zero, distinct from 131 ordinary ending records. Olympus had 26 ring-exclusion landmarks, a different class from the usual invalid disks. No matching designer override points were found on the three replay maps. No paired Kings Canyon history, so an override effect is untestable here. Ordinary marker centers on WE/SP had pooled R5 advantage +0.06 px [−1.25,1.36] (180 matches); no comparable ED layer. Marker CSV uses nearest center, not distance to disk edge. Inventory deduplicates marker XY, hence 113 Broken Moon vs 114 records.

## 5. Public legacy versus installed code

The [public helper implementations](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_utility_all.gnut#L1727-L1763) share the three radial formulas with the inspected client utility. Seeded calls are commented out in that public linear branch but present in the client. No standard BR caller or ring seed identified. The [public reverse expansion](https://github.com/R5Reloaded-ReMap/r5r_scripts/blob/1922bf360bd4b92a78aae766ffe2d75c0645a247/vscripts/sh_survival_deathfield.gnut#L1115-L1154) uses the distributed-style floor on its first cycle, not the similarly named edge helper. This motivated the test; it is not authenticated modern server code.

## 6. Playlist inheritance

Local build 26772072, playlist versionNum 11775409. The survival base inherits defaults. ED and SP Trio and Ranked definitions inherit their respective map bases; WE, ED and SP tournament variants use custom-match parents on map bases with tournament defaults. WE map base includes Trios defaults; no separate WE ranked leaf verified here. Map includes select desertlands, district and tropics tuning; all three list deviation 1 for indices 0–3 and 0.2 at index 4 (not R5→4 in the legacy expansion). WE/SP map blocks change control radii; ED uses the default assumption. No proof these are enforced in archived ALGS matches.

Duos defaults, custom duos and unhinged defaults explicitly reference radius index 2 for final SPL. Hopscotch clears that variable and enables scripted endings; some unhinged variants also clear it. No explicit equivalent final-SPL setting found in the reviewed standard Trios, Ranked or tournament chain. Missing setting does not establish the runtime default. These are static build observations, not season-specific source snapshots.

## Scope

765 complete matches: Public S30 splits 1/2 (121/258 reference), Public S31 split 1 (177 development), separate archive (49 Public S31 split 2 and 144 ALGS S30 Y6 split 2: 112 PL, 32 Playoffs), 16 separate hand captures. S-prefixed rows are Public. No ED ALGS or S30 split 1, no historical replay for KC/BM/Olympus here. Only locked evaluation lists enter pairwise checks. Cohort rows overlap; source and season confounded. Paired match percentile intervals (3,000 resamples seed 782, NA under ten), unadjusted multiple comparisons on reused historical data. Only aggregate measurements and independent analysis code published.
