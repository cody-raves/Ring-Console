# Origin 05 · Preserving winners and testing reverse generation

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
