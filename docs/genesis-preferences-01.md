# Genesis: why 44 R5 misses outranked a winner

## Question and boundary

In one **retrospective** E-District example the first disk with at
least 80% overlap ranked 45th under [Evidence 513](evidence-513-02.md).
The earlier direct predictor did not rank this grid. No blind score,
image, ID, location or live record is used for evaluation. The case
motivates the hypotheses only. No training, tuning, model edits,
promotion or use of the live test pool.

## Registered before intake

- Explain the score difference for each of ranks 1–44 against 45
  by exact pairwise Shapley attribution on the frozen model's log
  odds. Average contributions across these comparisons; separately
  show first vs 45th. Swap one input at a time as a sensitivity
  check. Swaps can break geometric correlations. This explains the
  predictor, not the game or a causal effect.
- Test six inputs suggested by this case: inward heading, distance
  from map center, historical movement mass, local open area,
  continuation gap and alignment with the last pull. For each,
  neutralize that input only by averaging the frozen logit over
  **all 513 values of that input in the same game** while holding
  the other columns fixed. No label, estimated winner or cross-game
  input enters that calculation. Compare each diagnostic ranking
  to unmodified Evidence. Keep the original global ID tie rule.
- Use [Contrast 64](contrast-64-01.md)'s reserved Storm Point
  schedule (30,500 / 15,000 / 8,000 / 4,000 / 2,000), eligible hash
  ranks **801–1200**. Recheck prior 800 and training exclusions,
  IDs, aliases, estimates, map projection and 6 px opening gates.
  No replacements for geometry failures. Leave 248 in reserve.
  The openings were screened previously; this is a new outcome
  test on a different map and older schedule, not E-District
  confirmation. The prior E-District holdout is exhausted.
- Generate all 513 from measured R1–R4, with R5 radius half R4.
  Seal rankings before grading. One first choice per game,
  IoU ≥ .80, including games without a qualifying candidate.
  Report switches, rescues, lost hits, mean IoU and first-winner
  ranks. Six two-sided exact paired McNemar comparisons, Holm
  family correction at .05. Require a hit advantage after correction
  and nondeclining mean IoU for a directional conclusion. Report
  unadjusted paired 95% intervals (10,000 whole-game resamples).
- Descriptive checks: how often within a game the winner beats
  a miss on each input in the direction of the E-District first
  pick (use the mean of the 44 for ties), half credit for ties,
  equal game weights. Also check the top 45 where both exist.
  These are not first-pick hit rates. Report games where the
  first winner ranked below 44, plus top-k coverage. No retest.

Frozen Evidence model SHA-256: `833e2a509aad8a0d1e3c2f025a27e72d7df0aa80b6bb24d3e613fcfa6e2a88de`.

## Credits

[Placement / Rings](https://placement.gg/rings/) and its upstream
providers Overstat, Apex Legends Status and ALGS supply the archive.
[akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)
pointed to it. [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
provides calibration; [WintryWind7](https://github.com/WintryWind7/ApexRingLab/tree/7f7f2e1d14592db926782333e5f52debd11626d4)
is an opening check. [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired earlier reverse-geometry work. [Genesis Motion](genesis-motion-01.md#credit-and-sources)
lists additional exclusion sources. See [Origin 05](origin-05.md)
for prior menus. No third-party model code or weights imported.
Only aggregate evidence and verification digests are published.
