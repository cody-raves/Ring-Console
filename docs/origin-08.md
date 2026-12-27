# Origin 08 · Rejection, ranking and fallback

## Protocol before replay

**Question:** can a staged selector choose an 80% IoU winner first more
often, without relying on more guesses? These are competing hypotheses
about useful decisions, not recovered server rules. Keep predictors
unchanged. No live, reserved blind or previously fitted model inputs.

Use the pinned [Origin 02](origin-02.md) split. Fit once per round on
310 historical public WE/SP games. Withhold 133 public E-District games
(entire map) and separately 142 tournament games (73 WE, 69 SP) from
all fitting. All have been studied before by the project. Check IDs and
near-duplicate openings. Seal each round's entire held batch before
querying its targets. Use actual prefixes, not recursive paths. R5 primary;
R3 and R4 descriptive. No retuning on the transfers.

Use the identical 64 mixed-distance proposals from [Origin 05](origin-05.md)
for all arms, retaining its original 2D first pick. Test all eight
combinations of these switches, including all off and all on:

1. **Early rejection:** drop disks with fewer than 36/48 open witnesses,
   restoring all if none survive. Count any game losing all available
   winners. Earlier R4 evidence on a single radius does not settle this
   question for a mixed menu or for R5.
2. **Soft ranking:** instead of the original open-first pick, use a
   fresh, fixed ridge regression of the 80% indicator on within-game
   differences in travel, previous and inward alignment, center/path/disk
   openness and static 3D height features. Each game has the same weight.
   Use local vertical spread (nine nearest XY points), local median
   minus minimum within 2,000 world units, and support. Unsupported
   height receives training-mean imputation, not a veto. Also fit the
   same ranker without any 3D features. No map ID or future rings.
3. **Late fallback:** examine up to eight ranked survivors in order.
   Retry only on a supported local access failure: fewer than half the
   other 127 nearest XYZ points connected to the closest point by
   [Origin 04](origin-04.md) graph links. Require nearest XY within
   256 units and 128th XYZ within 2,000; use median local Z. Unknown
   means no veto. If all inspected sites fail, restore the first.
   This is a static proxy, not collision or real-time mover data.
   Give credit for only the final single choice, never best of eight.

Tie order: original 2D first, then mean openness, incoming alignment
and menu order. Report ≥80% first picks, mean IoU, winners rescued
and spoiled, menu survival, retry counts, and comparisons with the
same full pipeline minus one stage. Secondary control: rotate height
and access queries 90° around the parent at prediction time, holding
the fit and original proposals fixed.

Primary comparison: all on vs all off, paired exact one-sided test of
gains vs losses at .05 on ED; require net gains, nondecreasing mean IoU,
and more hits than the rotated control on **both** transfers. Report
paired whole-game 95% bootstrap intervals (19,999 draws). Component
contrasts are exploratory. No promotion. Even a pass needs prospective
confirmation. Publish aggregates only.
