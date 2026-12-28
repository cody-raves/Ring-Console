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
