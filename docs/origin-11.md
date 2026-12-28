# Origin 11 · Preserving R5 winners in two slots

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
