# Origin 05 · Preserving winners and testing reverse generation

**Keep multiple distances for the next 64-option selector experiment.**
At the same budget of 64, the mixed rule kept an R5 winner in 265/275
historical games instead of 206/275. It also improved on each map in a
separate 310-game development replay. **The primary 32-site test failed.**
All menus include the same baseline first pick. No gain in first-choice
accuracy is claimed. No predictor, live call or blind result changed.

## Protocol before replay

Use [Origin 04](origin-04.md)'s two previously studied historical sets:
133 public E-District games and 142 tournament games (73 World's Edge,
69 Storm Point). **Not new blind evidence.** No training, changes to
predictors, reserved tests, live data or automated promotion. Seal all
menus from the measured prefix before revealing the next round. Keep
observed later geometry exclusively in the scoring and diagnostic pass.

### A. Can we keep ≥80% IoU options without making more guesses?

Evaluate R3, R4 and R5 separately, with R5 primary. Keep Origin's fixed
radius ratios (.533 SP or .615 other R3; .5 R4/R5). Use the same 64
headings and 87.5% of available travel, plus a 513-site grid: center and
64 directions at each eighth of the available shift. Measure how many
games have **any** winner on each grid; this is not a deployable score.

- Test 8, 16, 32 and 64 sites. Hold the first pick constant: the same
  2D baseline as Origin 04 (open center, path and disk averaged, then
  continuation and heading index). Include it in every budget.
- Controls: the top 2D ranks on the 87.5% shell, even angles on that
  shell starting at the baseline, and even angles on two shells split
  evenly between 87.5% and 50%. Also compute expected random retention
  with the first choice fixed and remaining draws from the full grid.
- Challenger: greedy coverage of **hypothetical** equal-radius target
  centers on the 513-site grid, adding the choice covering the most
  still-uncovered mass at ≥80% IoU. Half the mass on the 87.5% shell,
  half uniform across all 513 sites. No archive frequency estimates.
  Resolve ties by lower grid index. Check uniform grid mass separately.
  These are candidate sets, not a learned order of confidence.
- Primary comparison: 32-site challenger vs 32 evenly spaced directions
  at 87.5%. Require positive retention change on both cohorts, paired
  one-sided exact sign p ≤.05 on ED, no loss in best available mean IoU
  on either. Report paired gains/losses, eligible denominator and
  whole-game bootstrap intervals. All other checks descriptive.

### B. Try to break the backward hypothesis

Use the measured shift distance for each transition R2→3 through R4→5.
Test two narrow rules: uniform bearing of the larger center about the
smaller (reverse), or vice versa (forward). Compare mean outward cosine
relative to the fixed anchor's radial direction from the map midpoint
against 720 rotations per game at half-degree increments. Condition on
centers in bounds. Two-sided conditional Monte Carlo (9,999 draws);
Holm correction across six tests per cohort. Require adjusted p ≤.05
and same direction of departure in both cohorts for a replicated
rejection. Repeat separately requiring unmarked centers or entire disks
in bounds. Check adjacent movement alignment vs within-map permutation.
Neither nesting nor rejection of a uniform kernel identifies causal order.

### C. Try to falsify file-derived explanations

Separate offline review of exported settings, scripts and compiled client
references. Distinguish observable client behavior from server selection.
Specifically test whether the 0.2 setting paired with the fifth radius
could cap **incoming** center travel at 20% of the R4–R5 radius gap.
Count violations, including a four-map-pixel allowance and a sensitivity
restricted to measured radius ratios within .05 of .5. Historical mode
and version may differ. Do not infer a replacement formula by elimination.

Additional file-led diagnostic before scoring: a generic circle sampler
suggests testing uniform **area**, not just uniform direction. In the
unconstrained uniform-area model squared fractional travel is uniform
on [0,1]. For each cohort and step, compare the share with travel
≥87.5% against 1 − .875² (two-sided exact binomial, Holm over the three
steps per cohort). Also report mean squared travel without clipping
measurement overruns. This is an unconditioned model, not a test of a
sampler followed by terrain, boundary rejection or other weighting.

## First replay result and exploratory follow-up plan

The prespecified 32-site mixed rule failed: 104 vs 97 ED, 103 vs 108
tournament. At 64 sites it retained 129 vs 97 ED and 136 vs 109
tournament. These are options, not first-choice hits. The 20% incoming
cap failed in 269/275 games even with four pixels of slack. Simple
uniform direction failed for both generation orders. Details below.

After the main tests, before comparing these labels against marker disks:

- On WE and SP tournament history only (no equivalent verified ED
  layer), check whether **any** authored ending disk intersects R5.
  A point that must lie in R5 and inside such a disk requires intersection.
  Test exact XY and an additional four map pixels; report nearest-edge
  gaps for misses. Also test containment of at least one marker center.
  No inference to event modes, other builds, or a terminal point that
  need not remain inside R5. Check R3 and R4 separately for context.
- Against the same frozen menus, measure paired gains and losses at
  64 choices, and how often all three rounds retain a winner within a
  game. Each stage resets to the observed parent; this is **not** an
  opening-only recursive path. Descriptive, no new selector.

## R5 follow-up result and extension plan

Even allowing four pixels, 14/73 WE and 46/69 SP tournament R5s
missed all listed authored disks. The 64-site mixed menu gained 65
games and lost six vs the fixed-distance shell across both main sets.

**Additional replication before inspecting its outcomes for this test:**
run the exact same fixed menus on the other 310 public histories
(164 WE, 146 SP) of the pinned project archive. No new training.
These are previously studied development games, separate from both main
sets; they are not new blind data. Use only true earlier rings to form
each menu. Primary follow-up: 64-site R5 mixed vs even at 87.5%;
require positive paired gain on **each** map; also report 32, all-round
availability, the fixed first pick, marker disk intersection, the 20%
cap check and direction sensitivities. No revisions to the original test.

## Verified results

### Candidate retention is not selection

Entries count games with one or more ≥80% IoU options. Each step starts
from the measured preceding circles. The baseline first choice is the
simple diagnostic from Origin 04, **not a score for the frozen engine**.
Full grid: one center and eight distances × 64 headings, with no extra
degrees of freedom for radius. Uniform grid mass is not uniform disk area.

| Set and round | First pick | All 513 | Fixed 64 | Mixed 64 | Gained / lost |
|---|---:|---:|---:|---:|---:|
| ED R3 (133) | 34 | 133 | 117 | 132 | 15 / 0 |
| ED R4 | 23 | 133 | 122 | 133 | 11 / 0 |
| ED R5 | 12 | 133 | 97 | 129 | 34 / 2 |
| Tournament R3 (142) | 41 | 142 | 124 | 141 | 17 / 0 |
| Tournament R4 | 12 | 142 | 115 | 140 | 26 / 1 |
| Tournament R5 | 11 | 142 | 109 | 136 | 31 / 4 |

All three rounds available within the same game: 83 → 128 ED and
87 → 133 tournament. **Not** a recursively predicted sequence. All 513
sites always included a winner, so conditional retention here has the
same denominator as the all-game rate. Nothing in that claim supplies
the right index to a selector. At R5 the fixed first pick averaged
34.65% / 35.64% IoU; the hindsight best of 513 averaged 94.46% / 94.38%.

#### R5 budget checks

Every cell is ED (133) / tournament (142). Random column is the expected
**percentage** retained, drawing without replacement after the first pick.
Ranked and even use one distance, split uses two, mixed and uniform use
the geometric coverage rule. Once hypothetical targets are covered,
remaining slots follow the declared index tie-break, not model confidence.

| Budget | Ranked | Even | Split | Mixed | Uniform | Random % |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 27 / 29 | 48 / 52 | 32 / 34 | 48 / 38 | 22 / 20 | 21.5 / 19.8 |
| 16 | 42 / 51 | 86 / 86 | 62 / 69 | 76 / 74 | 44 / 37 | 33.5 / 31.5 |
| 32 | 61 / 73 | 97 / 108 | 112 / 110 | 104 / 103 | 106 / 114 | 51.9 / 49.8 |
| 64 | 97 / 109 | 97 / 109 | 124 / 133 | 129 / 136 | 126 / 136 | 74.6 / 72.8 |

Primary mixed minus even at 32: ED +31/−24 games, +5.26 percentage
points (95% paired interval −6.0 to +15.8, exact one-sided p=.209);
tournament +28/−33, −3.52 points (−14.1 to +7.0). Best available mean
IoU improved (82.5% → 84.8%, 82.9% → 84.2%) but does not rescue
the failed retention criterion. The 64-site finding is secondary.

#### Other public history, tested separately after the initial result

Previously used development data, not a pristine validation set. Only
prefixes were supplied to the menu builder. Source histories already
existed in memory; all three menus were sealed before computing scores.

| Set | R5 first | R5 even → mixed 32 | R5 even → mixed 64 | Gained / lost at 64 | All stages available, 64 |
|---|---:|---:|---:|---:|---:|
| WE (164) | 7 | 124 → 122 | 124 → 161 | 38 / 1 | 112 → 157 |
| SP (146) | 13 | 122 → 109 | 123 → 143 | 22 / 2 | 93 → 137 |

At 64, R3 WE 152 → 162 and SP 123 → 145; R4 WE 149 → 162
and SP 129 → 141. All 513 again included an option in each game
at every stage. This shows a repeated advantage in preserving options
at 64, not a unique optimal distribution or evidence that more
distances always help at a smaller budget.

### Additional falsification fixed before tracing rays

After the main result and the 310-game extension, test a stronger
restriction on a planned ending: a single point inside R5 pulls R2→3
and R3→4 **straight toward it without overshooting**, not necessarily
at full speed. The forward ray from each destination along its preceding
move must intersect the measured R5 disk. Test each and both, then
repeat with radius expanded by four map pixels and each direction free
to turn up to 15° in either direction. Exclude undefined rays. Even if
both pass, they may hit different points, so this is a generous necessary
condition only. Independently constructing rings around a destination
does not require straight pulls. Use the existing two main cohorts only.
