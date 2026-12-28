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

## Results: 400 previously ungraded Storm Point games

**Evidence picked 42/400 winners first** (10.50%; Wilson 95%
interval 7.86–13.89%). All 400 grids contained a winner: 3,946
of 205,200 candidates met the threshold. Uniform random choice
would yield 7.69 hits in expectation. A qualifying disk somewhere
in the grid does not imply that its identity was predictable.

| Input neutralized | First hits | Mean IoU | Median first winning rank | Top 45 covered | Pick changed | Hits gained / lost | Hit change, points [95% interval] | Raw p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Evidence (control) | 42 (10.50%) | 38.68% | 26 | 244 | — | — | — | — |
| Inward heading | 41 (10.25%) | 38.55% | 28 | 240 | 60 | 2 / 3 | -0.25 [-1.25, 0.75] | 1.000 |
| Distance from center | 42 (10.50%) | 38.68% | 27 | 242 | 53 | 3 / 3 | 0.00 [-1.25, 1.25] | 1.000 |
| Historical movement mass | 37 (9.25%) | 38.86% | 29 | 225 | 248 | 18 / 23 | -1.25 [-4.5, 1.75] | 0.533 |
| Local open area | 38 (9.50%) | 37.29% | 29 | 234 | 127 | 8 / 12 | -1.00 [-3.25, 1.25] | 0.503 |
| Continuation gap | 45 (11.25%) | 39.52% | 26.5 | 252 | 99 | 5 / 2 | 0.75 [-0.5, 2] | 0.453 |
| Last-pull alignment | 45 (11.25%) | 39.30% | 22 | 264 | 123 | 9 / 6 | 0.75 [-1, 2.75] | 0.607 |

Each row after the control changes **one input only**. Neither
of the two three-hit gains is reliable: every paired interval
includes zero and all six Holm-adjusted p-values are 1.000.
This does not prove equivalence. The inward-heading change
that improved the example's rank cost one net hit here.
No change passed the adoption criterion. All models stay frozen.

Evidence covered 42, 71, 110, 219, 244, 244 and 267 games in
its first 1, 5, 10, 32, 44, 45 and 64 choices, respectively.
The first winner ranked 45th or worse in 156 games (39%); none
was exactly 45th. Of 358 first-pick misses, 202 had a winner
elsewhere in the top 45. A perfect reranker confined to those
45 could reach at most 244/400 (61%) on this sample. The other
156 misses require bringing candidates in from outside the list.

An independent scalar overlap calculation agreed with vector
grading within 1e-9 and on every threshold decision. Regrading
reproduced the report SHA-256: `4635917b0c095718c27332ab76c8b59fb6a62f4f1b6f69212f1de522978ef63f`.

## Which preferences still distinguish winners?

These percentages compare a random qualifying candidate with
a random miss **in the same game**, averaging games equally
and splitting ties. They are not first-pick hit rates. Only
244 games had both kinds in Evidence's top 45. The first and
last columns of numbers are the registered comparisons. The
middle column is a **post-grading exploratory check** on those
same 244 games, to hold the match mix constant.

| Preference of the example's first pick | All 513, 400 games | All 513, same 244 | Top 45, same 244 |
|---|---:|---:|---:|
| Heading less toward map center | 60.18% | 67.30% | 52.13% |
| Farther from map center | 63.78% | 73.67% | 53.66% |
| More historical movement support | 74.42% | 86.46% | 49.26% |
| More local open area | 46.83% | 45.15% | 49.51% |
| Smaller gap from continuing last move | 56.75% | 73.55% | 45.29% |
| More aligned with last pull | 61.95% | 76.65% | 45.34% |

Historical movement support separated winners from misses
across the grid but did little to break ties among the leading
choices. On the same 244 games, its 49.26% within the shortlist
had an exploratory 95% interval of 46.02–52.45% (10,000 paired
game resamples, seed 5145, unadjusted). The top 45 were selected
using these inputs already; this comparison does not show that
reversing a preference would improve predictions.

Next test to consider: measure how many games retain a winner
when the shortlist preserves distinct directions, then test
first choice **separately** on the retained options. Neither
this follow-up nor any model change was run on the 248 reserved
games. No live blind tests were added or rescored.
