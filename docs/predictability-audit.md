# Predictability audit · pause model development

## Scope fixed before the new calculations

No fitting, new predictor, threshold search, live or reserved data, or
deployment. Audit existing results, measure how similar the next moves
are when the available measurements resemble one another, and distinguish
client display evidence from placement logic. Report ≥80% first-pick
intersection over union (IoU) **separately** from mean IoU and availability
in hindsight. This is historical research, not a new blind test.

1. Cross-check published research claims and seal chains where available.
   Do not count reuse of one archive, inverted train/test splits, related
   models or multiple rounds as independent replications. Record what
   held up, what did not, and what has not been measured.
2. Estimate local repeatability on the pinned 443 public games and
   separately on the 142 previously studied tournaments. R3, R4 and R5
   each start from **all measured circles through the preceding round**.
   Pair games only within map and source split. Greedily take the closest
   disjoint pairs, stopping at floor(group size / 4) pairs per group, by
   maximum Euclidean (x,y,r) gap across earlier circles in 1,355-pixel
   map units. Break ties by archive order. Record sample size, actual
   gaps, and a ≤25-pixel subset; never call approximate pairs identical.
3. Primary: mean shortest angular separation of the two next pulls.
   Shuffle right members among the **same selected pairs** within each
   map/split 9,999 times. Count ties against us; correct the six lower-tail
   tests together by Holm at .05. Diagnose broad agreement (≤45°), opposing
   pulls (>90°), normalized travel gaps, and whether **one common absolute
   heading** on the 64-direction 87.5%-travel grid could hit both at 80%
   IoU when applied to each game's own parent. Keep unreachable games
   in the main denominator. An undefined bearing is omitted from angular
   statistics only. None of these comparisons establishes a ceiling for
   a model that can distinguish the games.
4. On all 142 tournament games compare the archived Origin 01 direct
   position + history + environment forecast with the expected result
   of a uniform heading at the same distance, and its probability score
   vs uniform. Report paired mean differences with 95% whole-game
   bootstrap intervals conditional on the old forecasts. No best-of-model
   selection. Count the exact best possible **menu** hit rate, not the
   best possible performance from all information.
5. Continue offline static analysis separately. Require a direct survival
   placement link before interpreting client settings, stage fields or
   consumer routines as a generator. Publish only aggregates.
