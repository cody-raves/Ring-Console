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
