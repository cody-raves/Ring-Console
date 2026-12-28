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

## Diagnosis and test freeze

The top miss (63.81% IoU) and first winner (85.79%) used 87.5%
travel. Three heading steps separated them. Of the 44 higher
scores, **41** benefited from the inward-heading input relative
to the first winner; the rest were neutral. Replacing that one
column in each miss with the first winner's value put 32 below it.
This uses hindsight and cannot be a selection rule.

| Input | Mean log-odds contribution to 44 leads | First vs 45 | Leads helped / hurt | Single-input flips |
|---|---:|---:|---:|---:|
| Inward heading | +.1446 | +.1116 | 41 / 0 | 32 |
| Distance from map center | −.0452 | 0 | 0 / 35 | 0 |
| Movement mass | +.0410 | +.1103 | 30 / 9 | 5 |
| Local open area | +.0275 | +.1662 | 17 / 27 | 12 |
| Continuation gap | +.0322 | 0 | 33 / 0 | 1 |
| Alignment with last pull | −.0144 | +.0162 | 22 / 18 | 2 |

Across **all** inputs mean log-odds lead was .1403; first vs 45
was .4043. Positive numbers favor the miss. Flip counts overlap.
All 44 had more estimated open area, yet the model's open-area
splits actually hurt 27 of them. Raw contrasts and score effects
are different. The signed descriptive tests use less inward, farther
from center, higher mass, more open, smaller continuation gap and
more aligned respectively.

Neutralizing inward heading without any target information moved
the first qualifying rank from 45 to 18; top-pick overlap rose to
71.28%, still a miss. No other single diagnostic rescued this case.
These are correlated features, not independent physical controls.

Eight synthetic tests passed. Exact path integration agreed with
directly substituting all 513 values for both diagnostic disks on
every tested input. The 64-tree decomposition reconstructs all
44 log-odds gaps. No case inputs are passed to transfer prediction.

Protocol and diagnostic SHA-256: `f177960d54ba83c98225baafcfc80da5c46383e72ae491c51bd50b0f2333b7b6`.

## Held-out sample

All 400 selected matches passed the historical geometry gates.
No replacements, duplicate keys or alias overlaps detected.
The closest joint R1–R2 openings were 6.11 px from the 1,849
training matches on this map, 7.06 px from the 800 previous
transfer matches and 6.45 px within this test (exclusion ≤6 px).
The roster was checked against 7,027 prior keys. The remaining
248 openings stay reserved, with no later rings evaluated.

Source: [Placement Storm Point](https://placement.gg/data/zones/mp_rr_tropic_island_mu2_landscape.json),
SHA-256 `199a0a37af0903467f0cd9aa7461f3529d1e957a3b38376cbabd1b510ecf39d1`.

Intake SHA-256: `254703ca1a67b023beb76d7d0f1c7a644b1e6aef660f31fab47c2032af8a6a69`.

## Sealed choices before grading

At 19:09:19 UTC on 2026-12-28, recorded the seven complete
orderings per match, including the frozen Evidence control,
from 205,200 candidate disks. All original probabilities matched
the classifier, a four-game permutation check passed and an
independent rerun reproduced the full selection digest.

Selections SHA-256: `756269b47b96bacb7fe49223607943e25dc8aacfacb956186f6cc69d65a29166`.
