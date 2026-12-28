# Genesis Backchain 01 — from the actual R5 back to R1

**Research credit:** [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L175)
motivated the map-specific pull point, radius-sensitive edge pressure,
narrower angle and longer travel at high pressure, and testing the limits
on other games. See [the original simulator](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/rings.js#L54-L99).
Independent implementation and estimates: no imported code, fitted constants,
lookups or predictions. Genesis supplies the evolutionary search and simpler
rival challenges. Compare [our earlier R5 reconstructions](reverse-r5.md)
and [the different one-step Inverse study](inverse-01.md).

## Plan before event evaluation

Only retrospective mechanism research. R5 is the last recorded circle we
use, not necessarily the final closure. Earlier rings are the unknowns.
No prediction claim about an unseen ending, no test of the server's order
of execution. No production, blind, reserved, or legacy intake data used.

- Fit only on the 443 pinned development matches. No event feedback.
  For each map evolve a pull origin O and an equation for outward
  expansion: let d be distance from smaller center to O and R the larger
  radius. Pressure f = clip((d + aR − b)/w, 0, 1)^p. Half-angle toward O
  = 180° × (1 − k f^q). Travel fraction = [f^t + (1 − f^t)U]^(1/h),
  U uniform, direction uniform inside the cone. Include linear powers
  and simpler rivals. No fixed 87.5% travel. Use real neighboring rings
  only in training and post-lock diagnostics.
- Use Genesis' population cycle (80 generations per map, seed 2801
  plus map index in WE/SP/ED order). Mutate terms and combine parents;
  challenge each leader by reverting individual changes. Rank by lower
  training energy score for normalized two-dimensional displacement
  using fixed paired simulation draws. Learn on folds 0–3, keep the best
  rule only if it beats the fixed starting rule on fold 4; otherwise
  keep the start. No manual reselection.
- Test on [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
  (Apex Legends Status match records): 2026 Split 1 playoffs/EWC,
  Split 2 PLQ and ENC qualifiers, WE/SP/ED. Require registered maps, unique
  IDs, complete first five, correct schedule and containment. Remove games
  within 6 panel pixels jointly in R1–2 of a development or other event
  opening, or either side of a near pair here. No filtering by fit.
  PLQ/ENC openings previously served in duplicate screening. These
  events are unseen by this learner, not hypothesis-independent: the
  public research informing this test studied the broader archive.
- Stage R5 separately; lock equations, simulations and control hashes
  before scoring R1–4. At rollout only map and R5 are available. Use
  development median radii for R4–1. Generate 1,024 trajectories per
  match per arm, never resetting at intermediate rings. Compare against
  empirical same-map/stage inward-relative historical resampling, plus
  uniform heading with the same historical lengths, the starting equation,
  and deletions (map offset, radius dependence, angle or travel pressure).
  Keep off-panel simulations; do not rescue poor fits.
- Primary: paired whole-match energy score on the concatenated eight
  center coordinates in 1,355-panel pixels vs empirical resampling.
  Lower is better. Report 95% paired bootstrap intervals (10,000 match
  resamples, seed 2801); require an upper bound below zero and gains in
  each event to claim replicated improvement. No event-level independence
  assumed. Mean center error by stage and map is secondary.
- Independently try to falsify hard limits with the true adjacent
  transitions after scoring: count exact and slack violations of angle
  and distance. Allow 2 panel pixels in displacement (angle slack
  arcsin(2 / length), skip angular rejection at ≤2 px; ±2 px for
  distance). A surviving violation refutes a universal strict bound for
  these measurements, not every reverse mechanism. No retries or post-test tuning.

## Before opening the grading stream

[Registered protocol](https://github.com/cody-raves/Ring-Console/commit/6c38ba359c2d208a7dafe88f4de43785c5e22501).
Of 189 records, one incomplete and two near prior openings excluded;
**186** retained (46 EWC, 70 PLQ, 70 ENC; 36 WE, 86 SP, 64 ED).
Source **eastiro / Apex Ring Lab**, release 235150f. Split intake SHA-256
`f01f2f05e168ae680cd1dbea5ecbb16ad616b1279aa785ba3ed3cc42c93d3e78`.

**Fitted equations** (credited geometric hypothesis: Faxer07; new Genesis
estimates). Coordinates and distances in the 1,355 panel, y positive down.
Start O=(677.5,677.5), a=1, b=440, w=340, p=1, k=.65, q=t=1, h=2.
The two effective exponents are p×q and p×t; individual powers are
not separately identifiable. Full pressure half-angle is 180° × (1−k).

| Map | O (x,y) | a | b | w | p | k | q | t | h | Half-angle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WE | 688.5,732.5 | 1.09375 | 372 | 320 | 1.25 | .8375 | 1.375 | 1.78125 | 2.875 | 29.25° |
| SP | 683,630.75 | 1.09375 | 440 | 175 | 1.09375 | .81875 | 1.3125 | 2.34375 | 3.40625 | 32.625° |
| ED | 633.5,721.5 | 1.03125 | 372 | 235 | 2.28125 | .825 | .9375 | 1.375 | 2.71875 | 31.5° |

6,918 distinct search proposals across the three per-map runs (2,271 /
2,281 / 2,366); 357 discovery and 86 veto games. All three beat the
starting equation in the internal check. All controls share the same
development median radii and measured R5. Eight arms × 186 games ×
1,024 trajectories. Every path starts at R5; no intermediate recentering.

Training and path generation reproduced before grading. Call receipt at
2026-12-28 07:08:08 UTC (code and inputs, parameters, path hashes):
`fd85bd64ecc934fd482375719af612eb62dcb0e0baa66033293fffccb832cbe4`.

## Outcome — useful joint reconstruction, not a universal rule

The [pre-score lock](https://github.com/cody-raves/Ring-Console/commit/b198b4113f4fd44978d41f50e5250fdcf5dfa7a8)
was reproduced. All 186 games count. The primary energy score measures
the joint distribution of the four reconstructed centers: mean 8D
distance from a simulated path to truth, minus half the mean distance
between independent simulation pairs (first vs second halves).
Lower is better. Secondary error is distance from the mean simulated
center at each stage, averaged equally across stages and games.

| Games | n | Historical energy | Genesis energy | Paired Δ [95%] | Center error, historical → Genesis |
|---|---:|---:|---:|---:|---:|
| All | 186 | 101.21 | 75.20 | −26.00 [−30.02, −21.91] | 63.36 → 47.23 |
| EWC | 46 | 97.50 | 75.32 | −22.18 [−29.61, −14.79] | 60.79 → 47.14 |
| PLQ | 70 | 97.80 | 72.86 | −24.93 [−31.65, −18.30] | 62.00 → 46.08 |
| ENC | 70 | 107.06 | 77.47 | −29.59 [−36.49, −22.85] | 66.42 → 48.43 |
| World's Edge | 36 | 116.76 | 90.16 | −26.60 [−37.38, −16.71] | 70.83 → 56.37 |
| Storm Point | 86 | 91.16 | 67.51 | −23.66 [−28.91, −18.18] | 58.79 → 42.17 |
| E-District | 64 | 105.96 | 77.14 | −28.82 [−36.02, −21.71] | 65.30 → 48.88 |

The registered comparison passed: 25.7% lower joint energy, 25.5% lower
center error (Δ −16.14 px, paired interval −18.89 to −13.38). This is
against the empirical resampler on these games, **not** a comparison
to the earlier terrain challenger on different matches. Intervals are
conditional on this fitted model and sample, not uncertainty about a new
event or a different search. No event-specific tuning.

| Earlier center | Historical error | Genesis error | Error reduction | Mean fitted half-angle | Angle / distance / either violations after slack |
|---|---:|---:|---:|---:|---:|
| R4 | 21.60 | 20.00 | 7.4% | 139.1° | 4 / 5 / 9 |
| R3 | 53.20 | 44.62 | 16.1% | 116.0° | 5 / 6 / 10 |
| R2 | 75.99 | 52.46 | 31.0% | 86.6° | 8 / 13 / 17 |
| R1 | 102.66 | 71.82 | 30.0% | 42.0° | 8 / 14 / 19 |

**Why the distinction matters:** the ~30° value is the narrowest permitted
half-angle at *full* pressure. It is not a general directional tolerance.
The learned rule allows much wider turns for R5→4, where the gain was
smallest. Measured adjacent rings enter these limit checks only, never
the free rollout.

## Attempts to break the explanation

- Exact comparisons: 30 angle failures and 322 distance failures (337
  distinct steps). Separately recomputed with scalar geometry: 231 below
  the predicted distance floor and 91 over the containment limit. Small
  measurement differences matter especially at tangency.
- With 2 px slack, 25 angular and 38 distance failures remain; all 38
  are **shorter** than the predicted floor. 55/744 steps fail either
  test in 51/186 games. WE 11/144, SP 9/344, ED 35/256. No failures
  were discarded or corrected.
- Holding other terms fixed, energy worsened from 75.20 to 83.31 with
  the map midpoint, 90.28 without distance pressure, 187.45 without
  radius dependence and 206.18 without angle narrowing. Start: 107.51;
  uniform heading with historical lengths: 208.27. These are deletions
  without refitting, not independent causal contributions.
- The bounds were trained to approximate a distribution, not enclose
  every observation. This contradicts treating **these fitted equations**
  as strict rules, not Faxer07's separate parameterization. We did not
  test terrain retries or infer that the server decides R5 first.

Six synthetic tests passed, including explicit four-step replay,
containment and rejection of intermediate inputs. Original Inverse and
17 Origin receipt chains checked. Reproducible grading SHA-256:
`26d76af3ae97bca1407d6bdaaa3cd2baa16e5b57236f9a97503be2ecc1c581c9`. The three event sets
are now used historical evidence. No blind calls, live accuracy measures
or production changes. Next question: on separate data, can a model of
shorter-than-expected moves explain failures without degrading R5→4?

Follow-up: [Genesis Short 01 — testing short movements](genesis-short-01.md).
