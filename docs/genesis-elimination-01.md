# Genesis Elimination 01 — how far can we cut 513 R5 options?

A shortlist succeeds if **at least one** disk at IoU ≥ 0.80 survives
in a match that started with one. Also count individual qualifying
disks retained. Neither measure means we picked the right disk first.

## Credits

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply historical
matches. [akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to that archive. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides registration checks. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired the reverse geometry in our frozen baseline. See
[Motion 01](genesis-motion-01.md) for the full overlap sources,
map registration and archive pins, and [Origin 05](origin-05.md)
for prior menu work. No external model code or weights imported.

## Registered before fitting

- Use only the fixed 443 development games to estimate movement by
  map relative to the incoming heading. Leave Motion's first 900
  Placement games out of training and testing. Take the **next**
  300 per map by the same eligible hash order (301–600). Same pinned
  files, schedules, 6 px joint opening veto, alias, estimate, range
  and nesting checks. No replacement. This is a historical holdout
  from a known archive, not a live blind test or a future-season test.
- Input R1–R4. Same stay plus 8 distances × 64 headings, R5 radius
  half R4. Protect the frozen original first choice. Add candidates
  by how much **new** possible R5 area they cover at 80% IoU, with
  learned movement weights (Sieve) or uniform area (control).
  Test a shared geometric safety set designed without match outcomes.
  Check the equal-radius, fully nested idealization separately from
  actual measured retention. Also compare unrestricted geometric
  coverage, original score order, Motion order and random subsets.
- Seal complete nested permutations before grading. Report at
  513/256/128/96/64/48/32/24/16/12/8/5/3/1, and the smallest prefix
  with no observed loss. Report unreachable games separately.
  **Primary:** Sieve vs matched uniform-area control at 32. Require
  positive gains on each map and pooled paired exact two-sided
  p < .05 to credit learning. All other cuts and comparisons are
  descriptive. No tuning on these outcomes, model changes, blind
  files or automatic promotion. Only aggregate notes go to GitHub.

## Frozen specialist, before intake

The **63-site safety set** uses travel fractions 1/8, 3/8, 5/8
and 7/8. From incoming R3→R4 bearing rounded to the nearest of
64 headings, take heading indices starting at zero with strides
16, 6, 4 and 2 respectively, stopping before 64. That's 4+11+16+32.
Add the original first pick if not already present: at most 64.

**Why this covers the disk:** assume R5 is fully nested and exactly
half R4's radius. In units of that R5 radius its center lies in the
unit disk. At radial coordinate *t*, the nearest heading on shell
*r* with stride *s* has squared error at most
`t² + r² − 2tr cos(sπ/64)`. Split the disk where consecutive
bounds cross (approximately .231084, .491858, .727320).
Each bound is convex in its band, so checking both ends suffices.
The largest distance bound is .171874 rounded up, below .17475555
for 80% IoU. The unrounded bound gives at least 80.2966% IoU.
This protects **one or more**, not all individual winners. It is
not a guarantee under radius, measurement or containment errors.

- Fit: 164 WE, 146 SP, 133 ED. Rotate each training displacement
  into its incoming frame. Use per-map Gaussian smoothing (σ=.08
  movement units, normalized per game inside the disk), 20% uniform
  area mixture, 32 radial × 256 angular midpoints with area weights.
- Protect the original first pick. Order the remaining safety sites
  by marginal uncovered mass, then append unused frozen scores in
  order. Matched uniform uses the same sites and integration with no
  learned density. Separately try both weightings over all 513 until
  the midpoint grid is covered; these two lack the safety guarantee.
- Nine synthetic tests passed, including greedy vs direct residual
  evaluation, rotation, input rejection and retention metrics.
  Publish only the digest of the code, references and fitted rule.

Rule SHA-256: `916e73d2d9d3c9c8049086732770798b701fa863fa34be82ada2794e3f0d5a36`.

## Sealed before grading

All 900 selected games passed without replacements. No ID, alias
or ≤6 px joint opening overlaps with the first window. Another
4,427 eligible games remain outside both evaluations. No fresh
test outcomes used to choose the safety set, learning rule or cuts.

| Map | Scored if verified | Closest prior opening (px) | Remaining |
|---|---:|---:|---:|
| WE | 300 | 6.28 | 293 |
| SP | 300 | 6.71 | 1,249 |
| ED | 300 | 6.74 | 2,885 |

At 2026-12-28T08:48:19.448054+00:00 six complete nested orders were locked
for each R1–R4 prefix. SHA-256 chain:

- Intake: `de7ab2918e196d2727daf75e1dd333f86c0645b06af51b924a2983da67489085`
- Orders: `15dc49ba73799e26c433f6942df142e26c5a90f1559b91f9310afbfc7b8d6701`

## Results — 900 new historical matches

**513 → 64, with at least one 80% winner still available in 900/900.**
The reduction is 87.5% (449 candidates). Original top 64 retained
456 games; Motion retained 320. The improvement came from covering
distinct locations. The learned weighting **did not** clear its
predeclared comparison against geometry alone.

All 900 started with at least one winner. The 63 geometric sites
alone covered all 900; worst best-site IoU was 81.94%. The archive
had the nominal radius in 900 and strict containment in 883. The
17 slight overruns (maximum normalized travel 1.000582 rounded up)
passed empirically, not by the proof. For the 64-list the nominal
Wilson 95% interval is 99.57–100%, treating games as independent;
archive and map dependencies can make that optimistic.

### How far can we cut?

The frozen first pick already belonged to the geometric set in
92 games. Protecting it separately in the others meant **64** was
the smallest prefix of the locked Sieve ranking with no losses.
At 63 it kept 898, at 59 it kept 891 (99%), and at 45 it kept
859 (95.4%). The standalone 63-site set is not that top-63 prefix.
These are observed cutoffs, not a global minimum or a guarantee
that an arbitrary 63-candidate list will work.

Counts denote games retaining a hit; last column counts individual
winning disks out of 9,993. Flat and Sieve use the same safety set.
Open and Weighted use unrestricted greedy coverage with uniform and
learned weights respectively. Random is the expected game count
for sampling without replacement, with no protected pick.

| Left | Sieve | Flat | Original | Motion | Open | Weighted | Random | Sieve disks |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 513 | 900 | 900 | 900 | 900 | 900 | 900 | 900.0 | 9993 |
| 256 | 900 | 900 | 848 | 625 | 900 | 899 | 896.3 | 6754 |
| 128 | 900 | 900 | 683 | 450 | 898 | 898 | 828.6 | 3907 |
| 96 | 900 | 900 | 589 | 391 | 897 | 896 | 764.0 | 2975 |
| 64 | 900 | 900 | 456 | 320 | 894 | 892 | 645.9 | 1669 |
| 48 | 870 | 839 | 388 | 272 | 863 | 878 | 553.9 | 1273 |
| 32 | 756 | 743 | 321 | 226 | 711 | 781 | 428.5 | 915 |
| 24 | 674 | 632 | 271 | 197 | 564 | 673 | 348.9 | 756 |
| 16 | 549 | 384 | 215 | 150 | 302 | 536 | 254.4 | 586 |
| 12 | 476 | 264 | 177 | 130 | 191 | 461 | 200.4 | 498 |
| 8 | 348 | 139 | 136 | 102 | 125 | 349 | 140.7 | 357 |
| 5 | 252 | 78 | 91 | 79 | 95 | 248 | 91.7 | 253 |
| 3 | 158 | 61 | 69 | 67 | 71 | 155 | 56.7 | 159 |
| 1 | 38 | 38 | 38 | 42 | 38 | 38 | 19.5 | 38 |

Original top 64 kept **more disks** (2,411 vs 1,669) in **fewer
games** (456 vs 900). This is why picking the highest 64 scores
and protecting the most games are different goals. Sieve at 64
left one winner in 237 games, two in 568, three in 84 and four
in 11. Keeping every individual winner needed all 513.

### Matched test at 32

| Map | Games | Sieve | Flat | Gained / lost | Sieve at 64 | Smallest zero-loss Sieve prefix |
|---|---:|---:|---:|---:|---:|---:|
| WE | 300 | 248 | 253 | 33 / 38 | 300 | 61 |
| SP | 300 | 258 | 244 | 40 / 26 | 300 | 64 |
| ED | 300 | 250 | 246 | 35 / 31 | 300 | 64 |
| all | 900 | 756 | 743 | 108 / 95 | 900 | 64 |

756 vs 743 (+1.44 percentage points, exact paired p = .400).
World's Edge regressed. The unrestricted weighted arm reached
781 at 32, but left eight games without a winner at 64.
These other comparisons are exploratory, not new selection rules.

### Decision

Keep the geometric cover as a research control. No change to
any production or blind model. Sieve deliberately kept the first
choice fixed, so its first-pick result remained **38/900 (4.2%)**.
The next distinct question is whether a selector restricted to
that cover can improve first picks on other games while retaining
the original as an option. Do not tune and retest on this panel.

The training rule, full orders and grade reproduced identical
digests. Independent scalar IoU agreed with the vectorized scorer
on all 461,700 candidate classifications. No raw records, IDs,
weights or blind results included.

Report SHA-256: `5aeb3456911f0c749940aaf9acf56f4a5b2686c7068bf18bbf7556bcb82e4afe`.

Follow-up: [Arbiter 64 — selecting one R5 winner](arbiter-64-01.md).
