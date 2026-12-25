# Does terrain where two rings touch help pick a sequence?

**No reliable improvement.** With the same 50 paths, point terrain changed 69 of 193 historical validation picks. Four became complete hits and seven stopped being hits. Mean overlap fell 0.54 percentage points (paired 95% interval −1.88 to +0.70). Keep the existing selectors. This tests an interpretation of a [player heuristic around 4:00](https://www.youtube.com/watch?v=5KkjfaBq_Yc&t=240s), not the game's implementation.

[Observed behavior by split, map, ring and scale](contact-behavior.csv) · [Selection by split, map, selector and ring](contact-selection.csv) · [Geometry and ranking functions](contact_test.py)

## 1–3. Contact, mountain pixel and surrounding terrain

On a 1355-square grid, for older ring A and newer B take the unit direction u from A to B. The nearest inner rim is B + radiusB × u; clearance is radiusA − radiusB − center distance. Zero means tangency. Ignore concentric pairs, off-grid rounded contacts and clearance below −3 px. Tight means clearance ≤ max(3 px, 10% of radius difference); also tabulate absolute clearance ≤3 px for behavior.

Read the static mountain mask at the rounded point and as fractions within 10, 30 and 60 px disks (off-grid blocked). At least half blocked defines the neighborhood group; ranking uses continuous shares. Open means outside this mask, not confirmed playable. No invalid-zone layer in the added feature.

## 4–5. What actually followed contact?

Hard = next center travels ≥90% of its available radius difference within 45° of the incoming direction. Center = travels ≤25%. Back = negative projection excluding center. Other = remainder. These are test definitions; a player may mean something different by centering.

| Prior pair → target | Hard after blocked contact | Hard after open contact |
|---|---:|---:|
| R1–2 → R3 | 12/39 (30.8%) | 73/139 (52.5%) |
| R2–3 → R4 | 4/13 (30.8%) | 32/104 (30.8%) |
| R3–4 → R5 | 1/10 (10.0%) | 30/84 (35.7%) |

At R3 the strict 3 px check was 12/30 vs 72/123. Tight contacts produced only one centered R3 in each group, so less continuation does not imply centering. Blocked vs open hard R3: World's Edge 6/23 vs 23/63, Storm Point 5/12 vs 49/70, E-District 1/4 vs 1/6. The last comparison is especially sparse.

## 6. Can the feature choose better paths?

Kept the 8,192 generator and unified 50 fixed. Only R1 and R2 were observed for selection; later contacts use each candidate's own rings. Add weighted tight × (hard − center) × (2 × blocked share − 1) to confidence scaled by its within-list standard deviation. Choose one whole path. Point and neighborhood weights +0.5 for all transitions, opposite −0.5 at point, opening +0.5 at point for R3 only. Development searched four scales × five weights (0, ±0.25, ±0.75) independently per transition: 500 settings per map. Maximize complete hits, then average overlap, then minimize total absolute weight. All three maps chose zero.

| Archive selector | Complete hits / 193 | Mean disk IoU % |
|---|---:|---:|
| Raw confidence / tuned | 30 | 34.02 |
| Point | 27 | 33.48 |
| Opposite | 26 | 33.22 |
| Opening only | 27 | 33.47 |
| 10 / 30 / 60 px | 27 / 27 / 29 | 33.60 / 33.28 / 33.47 |
| Current with fallback | 30 | 33.76 |
| Hit-first | 32 | 36.61 |
| Repair | 30 | 36.95 |
| Independent recursive benchmark | 35 | 36.65 |

A complete hit requires all three predicted centers inside their respective observed disks. IoU is intersection divided by union, averaged over R3–5. CSV changes, gains, losses and percentage-point differences compare to raw without fallback, isolating the added rule. Paired percentile intervals resample matches 5,000 times (seed 700; NA below ten matches), not adjusted for multiple comparisons. Picks locked before scoring, manifest SHA-256: 9dcf7462e416d1db082e8d76dbfd1033c7affcafe0b92a42292d5088c0a38b22.

## 7. Map, season and population checks

| Slice | n | Hits raw → point | R3 IoU % | R4 IoU % | R5 IoU % |
|---|---:|---:|---:|---:|---:|
| World's Edge | 93 | 10 → 10 | 68.13 → 69.79 | 28.44 → 29.66 | 8.25 → 7.86 |
| Storm Point | 87 | 17 → 16 | 60.15 → 58.25 | 26.21 → 25.06 | 9.67 → 8.80 |
| E-District | 13 | 3 → 1 | 69.96 → 68.26 | 41.68 → 33.39 | 10.95 → 5.24 |
| Public S31 split 2 | 49 | 8 → 4 | 66.89 → 66.96 | 31.49 → 27.71 | 8.66 → 5.70 |
| ALGS S30 | 144 | 22 → 23 | 63.89 → 63.65 | 27.25 → 27.88 | 9.21 → 8.93 |
| Separate hand captures | 16 | 3 → 3 | 59.89 → 60.47 | 32.73 → 30.73 | 14.58 → 12.17 |

765 complete matches, 2,295 observed transitions. Public S30 splits 1/2 (121/258, reference only, no frozen lists) and S31 split 1 (177, development) are behavior-only in the public tables. Blocked/open hard R3 rates were 23.8/48.9%, 24.4/48.9%, 53.8/54.0% respectively, then 21.4/37.9% on Public S31 split 2 and 36.0/56.4% on ALGS.

Archive = Public S31 split 2 plus ALGS S30 Y6 split 2 (112 Pro League, 32 Playoffs). Map and population rows overlap; do not sum them. No E-District ALGS or Broken Moon comparison. Five mixed aliases excluded. Season and population differ together; this does not isolate a patch or competitive effect. Historical validation was kept out of tuning but reused across studies, not fresh prospective evidence. Only aggregate tables and scoring logic are shared here, not private match paths.
