# Which directions are open at ring contact?

**Keep the selectors unchanged.** Across 193 historical validation matches, no directional rule increased complete hits overall. The terrain-shape rule improved average overlap by 0.11 percentage points (paired 95% interval −1.05 to +1.28) but lost one complete hit. Its strongest lead was Storm Point ALGS, not Public.

[Selection results by map, ring and split](directions-pick.csv) · [Historical turns vs mirrored turns](directions-obs.csv) · [Feature code](contact_directions.py) · [Contact definitions and scoring helpers](contact_test.py)

## Frozen selection

Each row picks a single R3–5 path from the same 50 of 8,192 paths using only the actual R1–2 and the proposed later rings. A complete hit places all three predicted centers inside their respective observed disks. IoU is disk intersection divided by union, in percent. The comparison is against raw shortlist confidence without fallback to isolate the new signal.

| Rule | Changed | Hits | Gained / lost | R3 | R4 | R5 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 30 | 0 / 0 | 64.65 | 28.33 | 9.07 | 34.02 |
| Slide along boundary | 93 | 24 | 6 / 12 | 64.20 | 26.45 | 7.46 | 32.71 |
| Reflect incoming direction | 85 | 24 | 4 / 10 | 63.14 | 26.11 | 7.43 | 32.23 |
| Nearest opening | 75 | 24 | 3 / 9 | 63.05 | 26.26 | 7.72 | 32.34 |
| Terrain shape | 41 | 29 | 4 / 5 | 64.91 | 28.23 | 9.25 | 34.13 |
| Development choice | 13 | 29 | 0 / 1 | 65.02 | 27.97 | 8.82 | 33.94 |

For context, current with fallback scored 30 hits / 33.76%, hit-first 32 / 36.61%, repair 30 / 36.95%, and the independent recursive benchmark 35 / 36.65%. The directional tests modify raw confidence only, not these other selectors.

### Terrain shape: exploratory breakdown, not a new tuned winner

| Slice | n | Hits raw → shape | Mean IoU change (pp) | Paired 95% |
|---|---:|---:|---:|---:|
| World's Edge | 93 | 10 → 9 | −0.37 | −1.93 to 1.02 |
| Storm Point | 87 | 17 → 18 | +1.19 | −0.28 to 2.98 |
| E-District | 13 | 3 → 2 | −3.62 | −11.82 to 0.78 |
| Public S31 split 2 | 49 | 8 → 7 | −0.88 | −3.40 to 0.61 |
| ALGS S30 | 144 | 22 → 22 | +0.45 | −0.92 to 1.86 |
| Separate hand captures | 16 | 3 → 2 | −1.79 | −5.40 to 0.01 |

Storm Point R3/R4/R5 rose from 60.15/26.21/9.67% to 60.84/27.72/11.04%. ALGS gained 1.50 pp (71 matches), Public lost 0.17 pp (16). Only one Storm Point Playoffs pick changed and it accounted for the extra complete hit. Retest the fixed shape rule on new matches before considering it.

## Actual turns vs the other side

Mirror the observed next displacement across the incoming axis, preserving travel and turn magnitude. This tests left/right preference, not whether the mirrored destination would be legal. For each rule compare the mean actual alignment score minus mirrored score on active contacts only. The scores are not percentages and have different scales.

| Target | Slide | Reflect | Opening | Shape |
|---|---:|---:|---:|---:|
| R3 | +0.2583 | +0.0524 | −0.1817 | +0.0053 |
| R4 | −0.1470 | −0.0432 | −0.0336 | +0.0192 |
| R5 | −0.0274 | +0.0788 | +0.0627 | −0.0026 |

R3 aligned more closely to the boundary in 55 of 94 active cases (mean advantage 0.2583, interval 0.06 to 0.45). ALGS contributed 42/69, Public 13/25. In Public S30 split 1, S30 split 2, S31 split 1 and S31 split 2 the respective differences were +0.0333, −0.0611, +0.0582 and +0.1036. This weak historical consistency and the drop in hits argue against applying a general sliding bonus.

## Protocol and limits

Use the [previous tight-contact geometry](contact-terrain.md) for R1–2, R2–3 and R3–4. From the nearest inner rim, sample 32 evenly spaced rays starting along incoming movement, each at 10, 20, …, 60 pixels on the 1355 grid. Open means outside the static mountain mask; off-grid is blocked. No added invalid-zone feature. This estimates local directions, not navigable paths or server rules.

Require mixed terrain and a nonzero next step. Estimate the open-side normal by averaging rays weighted by their open fractions; require vector length ≥0.05 for slide and reflection. With unit next movement v and unit normal n:

1. Slide: 1 − 2(v·n)², rewarding either tangent.
2. Reflect: cosine with the incoming direction reflected across the tangent, only when incoming points toward the blocked side.
3. Opening: if forward has fewer than five open samples, score cosine with the angularly nearest ray having at least five; average ties. No qualifying ray means no bonus.
4. Shape: open fraction of the ray nearest v minus the mean over all rays.

Inactive terms score zero. Add each rule at +0.5 per transition to within-list standard-deviation-scaled confidence. Separately search four rules × five weights (0, ±0.25, ±0.75) independently at three stages = 500 settings/map on 177 Public S31 split 1 development matches. Maximize complete hits, then mean IoU, then minimize total absolute weight. WE chose zero, SP opening (0,+0.75,−0.25), ED opening (0,−0.25,0). No ED archive picks changed under tuning.

Generation and shortlist arrays checked against frozen artifacts. Picks locked before validation scoring and rechecked on replay. Local lock SHA-256: 288d7771c40b0b9978d8e56c2b10458cc6d4a11562f770fda7bf9f05afca6994.

765 complete matches / 2,295 transitions including 379 Public S30 reference matches (121/258 across splits), development, archive and 16 hand captures. Reference and development appear in behavior tables only. Archive = Public S31 split 2 plus ALGS S30 Y6 split 2 (112 Pro League and 32 Playoffs). Map and population slices overlap. No E-District ALGS or Broken Moon comparison. Season and population cannot be disentangled. Archive matches have been used in previous studies; this is not prospective confirmation. Intervals are paired match bootstrap percentiles (5,000 draws, seed 700, NA below ten), unadjusted for multiple comparisons. Public release includes aggregate results and feature functions, not private paths.
