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
