# Origin 11 · Preserving R5 winners in two slots

**Do not replace the existing pair.** The new specialist retained a
winner in 28 games vs 36 before. It found 14 new games, but the
short-or-wide rule made 21 of the 22 losses unavoidable. The unchanged
switch rule got 14 first picks right vs 17 before. Research only.

## Registered design

Does reserving a genuinely different second option preserve more games
with an R5 IoU ≥80% than [Origin 10](origin-10.md)'s original pair?
Keep the same 64 mixed-distance candidates, the measured R1–R4 history,
and the frozen Origin 08 rank-one pick. One distinct alternative per
method, no extra slots. A pair succeeds if **either** option wins,
counted once per game. This is not the first-pick score.

Reuse the pinned historical archive only. Develop on 310 public World's
Edge and Storm Point matches; hold out 133 E-District games and 142
tournament games (73 WE, 69 SP) from all new fitting. These transfers
informed the hypothesis via earlier aggregate results. They are not
project-untouched or live blind tests. Do not read reserved or live data,
refit saved models, promote, or retune after evaluation.

1. Define short as strictly less travel than the incumbent. Wide means
   ≥90° separation **from the incumbent heading**, not from the previous
   observed shift. No stationary heading counts as wide. Keep the best
   frozen Origin 10 proposal under each constraint: short, wide, both,
   or either. Also compare its unrestricted alternative, Origin 08's
   second-ranked option, the highest distinct 2D reference, and the
   expected result for a uniformly random other option.
2. Train a new rescue ranker. Use five-fold out-of-fold copies of the
   incumbent on development games, never the held labels. Learn which
   alternatives win when the incumbent misses, using Origin 10 candidate
   features, relative motion, separation, previous turn, confidence and
   terrain contrasts. Within-game centered ridge, penalty .15, hit-only
   target, no tuning. **Primary:** highest rescue score among short OR
   wide alternatives. Also report the unrestricted rescue score. Break
   rounded ties by menu order. Fail closed on an empty required pool.
3. Verify previous receipts, inputs and calls. Seal all held decisions
   before querying historical R5. Independently verify IoUs. Count
   retained games among all games and reachable games, gains and losses
   vs the Origin 10 pair, and recoveries among games solvable only
   below 87.5% travel. Separately apply the unchanged Origin 10 switch
   rule to the primary alternative, using the original proposer's scores.
   Its behavior on changed inputs is diagnostic only.
4. Primary paired comparison against the Origin 10 pair on E-District:
   exact one-sided p ≤.05 and positive net retention in both transfers.
   Report paired whole-game 95% bootstrap intervals (19,999 draws).
   Other comparisons are descriptive. No picking a new primary from
   the results. Publish aggregate findings and verification only.

## Implementation freeze

[Registered plan](https://github.com/cody-raves/Ring-Console/commit/75eef45e4283620f011163d6152f52ed368c1396).
121 Origin tests passed, including omitted-outcome perturbation,
single vs batch prediction, stationary headings, quarter turns, duplicate
wins and empty pools. The specialist uses 43 features, centered over the
63 alternatives. Fit only on out-of-fold incumbent misses, including
games without any winning alternative. Standardization and clipping use
the Origin 10 routine. Scores, distances and angle dot products are
rounded to 12 decimals. The primary proposal must be short or wide;
the fixed switch rule can then select only it or the incumbent.

Implementation manifest SHA-256:
`e9f7e84e53c8dfd509b8d1ba70c9ab23149f85d6a7cf5ca4bbaca352b1d36d78`.

## Historical transfer results

The fit used 285 out-of-fold misses on the 310 development games. The
held cohorts had 129/133 and 136/142 games with at least one ≥80% IoU
option in the original 64. Below, count each game once if one or both
offered options won, **not** if a selector successfully picked one.
The last column counts recoveries where all winning options in the 64
traveled less than 87.5% of available shift (35 ED + 31 tournament).

| Second option beside Origin rank one | ED (133) | Tournament (142) | Total (275) | Short-only (66) |
|---|---:|---:|---:|---:|
| Origin 10 alternative | 17 | 19 | 36 | 0 |
| Origin 10, require shorter | 9 | 12 | 21 | 5 |
| Origin 10, require wider | 10 | 11 | 21 | 0 |
| Origin 10, require both | 10 | 13 | 23 | 8 |
| Origin 10, require either | 10 | 12 | 22 | 2 |
| Origin 08 rank two | 14 | 15 | 29 | 0 |
| Best distinct 2D choice | 15 | 18 | 33 | 1 |
| New ranker, unrestricted | 14 | 18 | 32 | 0 |
| **New ranker, require either (primary)** | **11** | **17** | **28** | **3** |

Keeping the incumbent and drawing the second option uniformly from
the other 63 would retain an expected 20.11 games. The primary retained
10.6% of 265 reachable games against 13.6% before. Unrestricted, the new
ranker again never proposed a shorter move. Constrained, it proposed
89 shorter moves and 187 wide ones, with one satisfying both.

### Primary decision and one-pick check

Pair preservation change vs the original pair, percentage points over
all games. Intervals are conditional on the fits; p is one-sided for
improvement. E-District was the registered test. **Did not pass.**

| Group | Gained / lost | Change (95% interval) | Exact p |
|---|---:|---:|---:|
| E-District | 5 / 11 | −4.51 [−10.53, +1.50] | .9616 |
| Tournament | 9 / 11 | −1.41 [−7.75, +4.93] | .7483 |
| Combined | 14 / 22 | −2.91 [−7.27, +1.45] | .9338 |

Better-of-two mean IoU in hindsight increased from 41.02% to 46.27%,
but fewer pairs contained an 80% winner. The unchanged Origin 10
selector switched off rank one on 67 games. Its **single** call hit
6 ED and 8 tournament games, down from 8 and 9. That is 14/275 (5.09%)
vs 17/275 (6.18%), with mean IoU 32.86% vs 34.64%. No deployment.

### Post-run diagnosis: eligibility vs ranking

Read back the locked choices and independently recompute eligibility
from angles and travel. Among the 265 reachable games, the incumbent
or some allowed alternative could still win in 160. The hard restriction
eliminated all winners in 105; in another 132 the ranker failed to put
an available winner in the pair. This leaves the observed 28.

Of the 22 previously preserved games lost, 21 had **no** remaining
winning option (10 ED, 11 tournament); in one ED game a different
allowed option could have won. The 14 gains came from nine wide and
five shorter moves, none both. Only three of those five games strictly
required a shorter move in this menu.

The pairs shared 14 winning games, all from the same incumbent.
Their union covered 50 games. That is a hindsight ceiling for choosing
between these pairs, **not** an achieved two-slot result. A follow-up
could test when to offer the diverse alternative instead of the ordinary
one, keeping the same two slots. There is no evidence here that a
prefix-only rule can make that choice reliably.

## Verification

[Implementation freeze](https://github.com/cody-raves/Ring-Console/commit/ceb789bc7907c514f1ea337b2070e68a505992ef).
The verification replay reproduced prior calls, prior scores and the
sealed study report. The separate diagnostic reproduced twice from the
saved calls without training or changing them. SHA-256 receipts:

- Protocol: `77bb633e7dd6411a766c94e3c9b22e0c880ca10d3c4cb9850f25cb6f5206111a`
- Fit: `3924b4ea563b3d74d9ee652860defcaf0b31d96c7d95956d9158024d2e338eba`
- Held calls: `a6f851cf7787ad9687f7d0eaf800413420ad2fcea60114614c95dac66c8131c3`
- Report: `db9a79eec4af8361337a151247fb523511f0243d7804eb978de06fbbb1533cdf`
- Post-run diagnostic: `e87e414bfe11f178804b8fa738e960e62eb8be7f2fa2b6d7e73853ac89668760`
