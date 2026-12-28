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

### First development cycle · not a fresh grade

Archive receipt `eff16d3508c4ddbae5e095afa2bb4c634c6e5f3c0c7eaea85ef896d127ee2ad4`.
The original rankings, source chain and disk IoUs reproduced for 1,182
historical matches. The four search folds contain 234/201/255/247 games;
the 245-game internal check is not part of the following figures.

| First pick | Hits / 937 | WE / 658 | SP / 279 | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen always-double | 103 (10.99%) | 60 | 43 | 43.53% |
| Discovery leader, step 19 | 141 (15.05%) | 77 | 64 | 48.15% |

36 specialist fits per fold × 32 distance/adviser combinations produced
904 distinct out-of-fold prediction sequences. Selection favored positive
net wins without mean loss, discounting high disagreement counts and
losses on individual folds or maps. The leader rescued 77, lost 39
and changed 893 picks. Fold hit deltas were +12/+8/+7/+11. The winner
of an adaptive search can be optimistic even when every individual
prediction was scored out of fold. No significance claim.

The leader shares a direction score across distances plus a separate
correction per distance. Each game's training mass is split across its
eligible distances and then across angles using squared positive IoU
excess above .55. Within-distance log scores are normalized to mean
density one before adding the predicted log fraction of winning sites
at that distance. Angle ridge 1, distance ridge 8; no adviser score
blend. The original frozen movement prior remains an input.

- Removing the eight extra geography features reduced hits to 129.
  This is a matched exploratory ablation, not evidence of a game rule.
- The top simple previous-travel cutoff scored 118. For the same .97
  cutoff, turning the forward prediction 90° or 180° scored 67 or 66.
- Six empirical historical-neighborhood rules scored 82–105.
  The best added two hits; the fixed blend tied the comparator.
- No new WE/SP games were identified in the [Placement index](https://placement.gg/data/zones/index.json);
  the metadata hash matched Timing 01. No reused histories count as new.

Search finish SHA-256:
`17d92e2ed5f7552b859ac283ee8a6e4d68f9ccf53cb07a60a10cf02a4acf1857`.
