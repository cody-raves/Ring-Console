# Selection 20 · autonomous R5 selection

Research only. Window: Dec 28, 2026 21:39:42 to Dec 29 05:39:42 UTC at
the latest. No edits to deployed predictors, prior models or scores.

**Goal:** on independently screened, previously unused games, make one
R5 call from the measured R1–4. At least 20% of all games must reach
disk intersection over union ≥ 0.80 on that first call. Compare against
the frozen [always-double rule](genesis-timing-01.md) on exactly the same
games. Require more hits, a two-sided exact paired McNemar p < .05, and
no decrease in mean IoU. A separate engineering aim is ≥95% of games
retaining a winner in 45 choices. Retention is not first-pick accuracy.

### Development, not confirmation

- Reuse only already graded historical cohorts for discovery. Start
  with [Tilt 01](genesis-arbiter-tilt-01.md) (460 WE),
  [Tilt 02](genesis-arbiter-tilt-02.md) (383 WE), and
  [Finalists](arbiter-finalists-01.md) (339 SP). The 438 Switch matches
  trained the comparator and are excluded. Check keys and joint R1–2
  center proximity, whole games only. Do not access live, reserved,
  blind or quarantined cases.
- Use the same 513 disks: stay plus 64 headings at each of eight
  distances. Learn angle preferences within distances and compare
  their nominees. Challenge pooled vs specialized directions, distance
  predictions and the existing advisers. Diagnose pruning separately.
- Assign games to five deterministic development folds by SHA-256 of
  `Selection20:v1:` plus the original key modulo 5. Search by holding
  out each of folds 0–3 against the other three. Freeze one challenger
  before a single internal check on fold 4. All five folds are spent
  historical data; adaptive search results are optimistic.
- Track changed choices, rescued and lost hits, map splits, overlap,
  distance and angle mistakes. Keep a checkpoint for each experiment.
  Change strategies on plateaus; do not run fresh grades in the loop.

**Fresh validation is pending.** Require independent provenance, alias
and opening checks, a prespecified roster and analysis, and published
forecast digest before grading. No repeated peeks or replacement of
losses. If the only records available are previously evaluated, report
development results and leave the milestone unverified.

### Credit

Historical matches: [BoYanZh / Apex-Ring-Searcher](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets);
opening controls: [ichang22](https://github.com/ichang22/Apex-Ring-Prediction).
Earlier reverse geometry inspired by
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex).
Frozen advisers build on [Evidence 513](evidence-513-01.md) and
[Genesis Diverse](genesis-diverse-01.md); see [upstream credits](genesis-motion-01.md#credit-and-sources)
for Placement.gg, Overstat, Apex Legends Status, ALGS, akilatrades,
eastiro and additional screening sources. Only aggregate findings
and verification digests are published.
