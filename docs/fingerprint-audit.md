# What can R1–2 actually tell us? A frozen generator audit

**The shortlist ceiling is 173/193 (89.6%) in hindsight, not a forecast of attainable accuracy.** Even 50 random draws without replacement from the same already-filtered pools would contain a complete hit in an expected 157.86/193 (81.8%). The shortlist adds 7.8 percentage points of coverage. One random choice from the shortlist scores only 6.1%. The frozen hit-first selector reaches 16.6%. No models trained, fitted or optimized; no new generation.

[Coverage by ring, map and source](fingerprint-coverage.csv) · [Similar openings and signatures](fingerprint-neighbors.csv) · [Grid, movement, radii and sensitivity](fingerprint-prints.csv) · [Diagnostic functions](fingerprint_audit.py)

## 1. Coverage ceiling vs decisions before reveal

A hit means the predicted center is inside the actual disk. Complete means one and the same sequence hits R3, R4 and R5. This is less strict than pinpointing centers. All numbers below are match counts; expected counts are fractional. The pool averaged 2,692 cached eligible sequences after filtering the original 8,192 draws. Every top-50 path was verified in its pool.

| Target | Pool contains hit | Random 50 expected | Top 50 contain hit | One random top-50 pick | Frozen hit-first | Separate recursive |
|---|---:|---:|---:|---:|---:|---:|
| R3 | 193 | 193.00 | 193 | 161.34 | 186 | 187 |
| R4 | 193 | 191.55 | 193 | 53.86 | 109 | 110 |
| R5 | 193 | 159.62 | 176 | 12.20 | 32 | 37 |
| Complete | 193 | 157.86 | 173 | 11.74 | 32 | 35 |

Of 161 hit-first misses, 20 had no complete hit left in the shortlist. The other 141 had one but it was not selected. That does **not** mean 141 outcomes were identifiable. The independent recursive comparator is not confined to the shortlist. Neither the best observed rate nor the hindsight limit identifies the underlying information ceiling.

| Complete paths | n | Random 50 expected | Top 50 | Hit-first | Recursive |
|---|---:|---:|---:|---:|---:|
| World's Edge | 93 | 81.78 | 84 | 16 | 13 |
| Storm Point | 87 | 64.06 | 76 | 15 | 21 |
| E-District | 13 | 12.02 | 13 | 1 | 1 |
| Public S31 split 2 | 49 | 41.37 | 47 | 8 | 8 |
| ALGS S30 | 144 | 116.49 | 126 | 24 | 27 |
| Hand, separate | 16 | 12.97 | 16 | 4 | 3 |

Random 50 uses the exact hypergeometric probability of at least one success per pool, summed across matches. It is not uniform sampling over the map. One random pick sums each list's hit fraction. The CSV also gives raw and repair selectors. The largest shortlist coverage gain over random lists was Storm Point.

## 2. Nearly identical openings

Each test match was paired to the nearest Public S30 reference on its own map by root mean squared Euclidean center distance across R1 and R2. No later rings or radii selected the neighbor. Reference sizes: WE 152, SP 130, ED 97. No exact opening repeated against that bank in validation. Among 40 pairs within 25 map pixels:

| Target | Disjoint actual disks | Still disjoint after aligning R2 centers |
|---|---:|---:|
| R3 | 0 | 0 |
| R4 | 7 | 7 |
| R5 | 31 | 27 |

Disjoint means no point could hit both disks. The aligned comparison translates the reference path by the R2 offset. R5 was disjoint in 19/25 WE, 11/14 SP and 1/1 ED before translation. Across all 114 pairs within 50 pixels, 78 R5 pairs were disjoint. Smaller final disks contribute to the contrast. The 25 px group includes 10 Public and 30 ALGS cases; reference matches may recur. These are similar inputs, not identical game states or a proof of randomness. Median absolute R5 center separation for all nearest pairs was 84.1/99.6/127.9 px (WE/SP/ED).

## 3. Generator fingerprints

All tested validation R2–5 center components lay within 0.01 px of the export lattice after accounting for registration. WE/SP use 1355/1024 map pixels per even export step; ED uses the stored inverse affine transform (about 1.112 px). This is consistent with image extraction; it cannot establish a server grid. Only two validation R5 centers exactly repeated a same-map reference center (one WE, one SP). No validation R1→R3, R1→R4 or R1→R5 signature repeated a reference sequence when rounding each step to 1 px distance and 5° absolute heading. That does not exclude noisier or locally rotated templates.

Absolute headings within 1° of any 15° multiple stayed inside the simulated 95% ranges for all 12 archive map × transition cells. Control: 2,000 isotropic heading draws retaining observed distances and rounding displacements on the grid. This does not test every angular period or account for map boundaries.

| Median travel as % of available radius difference | R1→2 | R2→3 | R3→4 | R4→5 |
|---|---:|---:|---:|---:|
| WE | 99.6 | 91.0 | 87.6 | 86.2 |
| SP | 100.0 | 98.9 | 92.5 | 89.0 |
| ED | 99.6 | 87.2 | 86.2 | 74.4 |

The strongest pattern is near-maximal early travel. Storm Point stands out: 64.4% of R2→3 gaps were within 3 px of tangency vs 32.3% WE and 23.1% ED. This describes distance, not which direction wins. The prints table also counts exact center pairs and displacement pairs rounded to 0.01 px within each slice.

## 4. Hidden radius information

Each validation target on each map took two measured radius levels about one export step apart. For each opening radius separately, compare downstream step lengths (higher minus lower radius in px) with 2,000 two-sided label permutations. NA unless exactly two levels and ≥5 observations each. The smallest archive p was 0.024 (WE R1 radius vs R4→5 distance, +2.62 px), not persuasive after 20 tests (Bonferroni threshold 0.0025); Public S31 split 1 had −0.26 px. No demonstrated radius key. R2 rows are descriptive, not forecasts. Neighbor radii match to 0.01 px; group medians are unadjusted.

## 5. Measurement sensitivity

Independently perturb each endpoint coordinate and radius uniformly by ±1 map px, 500 repeats, seed 781 + zero-based target index (also used for simulations above). For R5, membership in the 1° heading band flipped 18.1% WE, 21.0% SP and 24.2% ED. The ±3 px contact label flipped 9.6%, 10.2% and 2.7%. Apparent containment overruns occurred, but none exceeded 3 px in validation. This is a stress test, not measured instrument error. Hand captures do not share the Atlas grid.

## Scope

765 paths. Public S30 splits 1/2 (121/258) are reference only. S31 split 1 (177) is separate development history. Archive validation: Public S31 split 2 (49) and ALGS S30 Y6 split 2 (112 Pro League and 32 Playoffs). Hand captures (16) separate. S-prefixed CSV rows are Public. Map/source slices overlap. ED lacks S30 split 1 and ALGS; no Broken Moon. Coverage uses pre-reveal frozen evaluation artifacts only, not in-sample results. Hashes checked against prior manifests. This archive has been reviewed in prior studies and is not prospective. No private paths published.
