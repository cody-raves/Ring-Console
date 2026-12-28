# Genesis Soft 01 — does relaxing the minimum help a real first pick?

**Credit:** [Faxer07 / Ring-PredictV1-Apex](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
for radius-sensitive reverse geometry and the idea of checking candidate
endings against observed rings. Independent implementation using the
unchanged [Genesis Backchain fit](genesis-backchain-01.md), the
[Short threshold finding](genesis-short-01.md) and [Inverse](inverse-01.md)
kernel widths. Records: [eastiro / Apex Ring Lab](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
via Apex Legends Status. [Earlier intake and source credits](measurement-intake.md)
for the overlap checks. No third-party code, weights or prediction tables imported.

## Before evaluation

- Test R3 from R1–2, R4 from real R1–3, R5 from real R1–4. Independent
  one-step calls, not an opening-only chain. Use only the visible parent,
  map and a bank of **443 development** histories for inference. No fitting.
  The earlier R2→1 misses are outside this forward test. Do not use any
  live, blind, reserved or legacy validation records.
- 513 proposals: stay, then 64 angles at eight distances from 1/8 to
  8/8 of available travel. Child radius .533 (SP) or .615 (WE/ED) of
  R2, then half the parent. Compute the same-map, same-stage Gaussian
  density of past child centers at each proposal (width three travel
  budgets). One control picks the highest density alone.
- For the paired test, multiply density by how well **each proposed child**
  can regenerate the visible parent under Genesis. Average a Gaussian
  of reconstruction miss (width .20 budgets) over independent uniform
  radial-input and cone-angle midpoint grids (16 × 64). Highest score
  wins; exact ties favor earlier menu order. No true child information.
- Hard: unchanged Backchain law. Soft: only change the minimum **physical**
  travel fraction m to m × (1 − .10 × max(0, 1 − |z−1|/.20)), where z is
  the unclipped Backchain pressure. Raise it to h before the usual draw.
  This permits up to 10% less at the switch, tapering to zero adjustment at
  0.8 and 1.2. Most discovery misses were smaller than 10% of room.
  Same angle law, priors and draw grid. This is a new forward test harness,
  not a change to or comparison against deployed weights.
- Primary: remaining Y6 Split 2 PL/playoff WE and SP games. Require
  verified projection and unique IDs, complete R1–5, standard schedule
  and containment within 4 panel px. Exclude all near openings (joint
  R1–2 XY distance ≤6 px on the same map) against peers, other events,
  development, Atlas PL/playoffs including flagged openings and the
  other two public intake sources; check auxiliary IDs too. Preliminary
  ceiling: 59 before all exclusions. No fresh ED group. These records
  were previously screened by opening and the external hypothesis drew
  on the wider archive. Learner-unseen, not prospective or idea-blind.
- Secondary: separately test the 150 screened LCQ histories, including
  ED. Not used by Genesis Backchain or Short, but already scored by
  Inverse. Never pool them into the primary group. No fallback substitution
  for missing primary evidence. Seal all first picks before grading.
- Primary metric: fraction of first picks reaching **disk IoU ≥80%** over
  the three rounds. Report paired gains/losses and mean IoU, not the
  best menu option. Bootstrap whole games (10,000 draws, seed 2813).
  Require a positive lower 95% bound on hit-rate gain in the primary
  group and a positive LCQ hit-rate difference for replicated benefit.
  Report changed picks and results by round/map; no statistical claim
  from a single subset. After grading only, count measured shortfalls
  greater than 2 px under both laws. Do not infer first-pick gains from
  easier constraint satisfaction, or tune on either evaluation group.

## Protocol lock

[Plan](https://github.com/cody-raves/Ring-Console/commit/1d2aa2218f8b7730f74fb87d53d951084c8f5307).
Ten synthetic tests passed, including equality outside the switch,
independent integration against the original simulator, input leakage
rejection, duplicate screening and whole-game resampling. The code,
unchanged Genesis parameters and development bank provenance are pinned
before primary intake and first picks. Configuration SHA-256:
`937b592bd2ae80d61585a653a8311d3dbef995bef9964afc254a1269b02621c1`.

## Picks sealed before grading

[Configuration lock](https://github.com/cody-raves/Ring-Console/commit/d582b5a5089a95f3bc203f07ec0119643b7ef8e1).
201 candidates; 152 unique opening exclusions (142 clean and 7 flagged
Atlas comparisons, 2 development and 3 auxiliary matches with overlap).
One further incomplete SP record. **48 retained**: 22 WE and 26 SP.
Separate LCQ: 43 WE, 49 SP, 58 ED. No overlap by ID with Backchain
or Short. No secondary results enter the primary decision.

Each round's full first-pick batch was hashed and read back before
advancing to the next prefix. The soft rule changed 4/1/4 primary
calls at R3/4/5, respectively, and 12/20/8 on LCQ. At most 9 of
144 primary outcomes could change (6.25 percentage points either way).
No outcome-dependent revisions.

Intake SHA-256: `06aff761b6858032ef0e3e878df9ec14d93714b775ce7983a0cb1109c4d0bbe7`.
Linked R3–5 calls and prefix chain:
`252d9b0a2e61a36ab547c160ec74383c8779ef1496a2236bbf8aebedb077d296`.

## Result — one extra hit, no replicated first-pick gain

[Calls sealed before grading](https://github.com/cody-raves/Ring-Console/commit/6c6f6056380a0c3a1369ad92b3e04d273f0fcd36).
Replaying the calls and grading reproduced both hashes. Independent scalar
disk IoU agreed on every chosen circle (maximum absolute difference
< 9e−15). No exclusions after the lock. Hits mean IoU ≥ .80 on the
one chosen circle. Mean IoU includes misses.

| Primary (48 games) | Calls | Density hits | Hard → soft hits | Mean IoU, hard → soft | Picks changed |
|---|---:|---:|---:|---:|---:|
| All | 144 | 0 | 14 → 15 | 39.93% → 39.91% | 9 |
| R3 | 48 | 0 | 11 → 11 | 55.29% → 55.29% | 4 |
| R4 | 48 | 0 | 1 → 1 | 31.62% → 31.68% | 1 |
| R5 | 48 | 0 | 2 → 3 | 32.87% → 32.76% | 4 |
| World's Edge | 66 | 0 | 4 → 5 | 35.59% → 35.64% | 4 |
| Storm Point | 78 | 0 | 10 → 10 | 43.60% → 43.52% | 5 |

One gain, no losses. Hit rate 9.72% → 10.42%, paired change +0.69
percentage points (95% interval 0.00 to +2.08). Mean IoU change −0.017
points (−0.163 to +0.105). Only one discordant outcome; the bootstrap
cannot quantify unobserved losses. Density alone averaged 17.65% IoU.
This comparison is not against the deployed engine.

| Separate LCQ (150 previously evaluated games) | Calls | Density hits | Hard → soft hits | Mean IoU, hard → soft | Picks changed |
|---|---:|---:|---:|---:|---:|
| All | 450 | 6 | 37 → 37 | 39.61% → 39.76% | 40 |
| R3 | 150 | 2 | 23 → 23 | 53.45% → 53.56% | 12 |
| R4 | 150 | 2 | 7 → 7 | 32.55% → 32.92% | 20 |
| R5 | 150 | 2 | 7 → 7 | 32.82% → 32.79% | 8 |
| World's Edge | 129 | 2 | 14 → 14 | 38.40% → 38.48% | 10 |
| Storm Point | 147 | 3 | 18 → 18 | 44.08% → 44.04% | 5 |
| E-District | 174 | 1 | 5 → 5 | 36.72% → 37.09% | 25 |

No LCQ gains or losses (8.22% each). With no changes in hit status,
the zero-width paired interval is not evidence of equivalence. Mean
IoU change +0.151 points (+0.020 to +0.290); density alone 20.19%.
This small secondary overlap gain was absent in the primary group.

### What changed

- Shortfalls more than 2 px under the measured minimum at R2/R3/R4/R5:
  primary 5/0/1/6 → 1/0/1/6; LCQ 12/13/4/5 → 5/7/1/5. The four
  primary exceptions removed were **all R2**, already visible before
  any forecast. LCQ removed nine shortfalls in R3–5 without a new hit.
- Exploratory inspection of the sealed picks: eight primary switches
  chose one distance step shorter. None changed hit status. The remaining
  switch was the sole rescue, on World's Edge R5. Both chose 7/8 travel
  from the full menu. Moving one 5.625° bearing reduced angular error
  from 8.55° to 2.92°; overlap rose from 79.70% to 85.71%. The measured
  shift was 98.64% of available travel. One example does not establish
  a directional rule or support locking distance.
- **Decision: retain the frozen rule.** Neither registered condition
  passed. A more permissive reverse equation can fit observed motion
  without improving the first forward choice. The separate result for
  E-District is not fresh confirmation. Both groups are now used. No
  model changes, new blind scores or conclusions about server behavior.

Reproduced grade SHA-256:
`e6dd210e1e73f63b8f5a6a9b22499e2613ce6231a1fea92f858ec1b94ddd8706`.

Follow-up: [Genesis Angle 01 — angle-only first picks](genesis-angle-01.md).
