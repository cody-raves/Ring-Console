# Does room for future rings help select a path?

**R3 lookahead is worth retesting, not deploying.** Rewarding R3 centers with more open R4–R5 paths changed 11 of 193 validation picks. Eight improved in mean overlap and three worsened. Complete hits rose from 30 to 31, entirely from one E-District match. The effect is small relative to existing benchmarks.

[Selection by map, split and target](space-pick.csv) · [Actual vs opposite turns](space-obs.csv) · [Feature and control functions](future_space.py) · [Ranking helper](contact_test.py)

## Selection from the same frozen 50

All five rules use only observed R1–2 and each proposed sequence. Each chooses one complete path. IoU is disk intersection over union in percent. Complete hit = all three predicted centers inside the respective actual rings. Deltas in percentage points use unrounded values relative to raw confidence without fallback.

| Test | Changed | Hits | R3 | R4 | R5 | Mean | Delta [paired 95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 30 | 64.65 | 28.33 | 9.07 | 34.02 | — |
| Destination | 8 | 29 | 64.37 | 27.54 | 8.57 | 33.49 | −0.52 [−1.23, −0.02] |
| Travel corridor | 15 | 30 | 64.44 | 27.87 | 8.66 | 33.65 | −0.36 [−1.04, 0.29] |
| Compression | 12 | 30 | 64.95 | 28.32 | 8.91 | 34.06 | +0.04 [−0.53, 0.56] |
| Future R3 + R4 | 12 | 31 | 65.25 | 28.65 | 9.13 | 34.34 | +0.33 [−0.31, 0.97] |
| Reverse consistency | 10 | 30 | 64.87 | 28.07 | 8.84 | 33.93 | −0.09 [−0.67, 0.44] |
| Future R3 only | 11 | 31 | 65.41 | 28.61 | 9.31 | 34.44 | +0.43 [0.04, 0.94] |
| Future R4 only | 1 | 30 | 64.69 | 28.35 | 9.07 | 34.04 | +0.02 [0.00, 0.06] |
| Favor fewer options | 14 | 30 | 64.68 | 28.27 | 8.82 | 33.92 | −0.10 [−0.79, 0.69] |
| Development choice | 14 | 32 | 64.11 | 28.51 | 9.57 | 34.06 | +0.05 [−0.78, 0.98] |

Development won three and lost one complete hit versus raw. Current with fallback: 30 hits / 33.76%; hit-first: 32 / 36.61%; repair: 30 / 36.95%; independent recursive: 35 / 36.65%. These are comparators, not the base for the added terms. Nothing here beats the strongest benchmarks.

## Where R3-only lookahead helped

| Slice | n | Picks changed | Hits raw → new | Mean IoU raw → new | Delta pp |
|---|---:|---:|---:|---:|---:|
| World's Edge | 93 | 3 | 10 → 10 | 34.94 → 35.07 | +0.13 |
| Storm Point | 87 | 7 | 17 → 17 | 32.01 → 32.49 | +0.48 |
| E-District | 13 | 1 | 3 → 4 | 40.86 → 43.03 | +2.17 |
| Public S31 split 2 | 49 | 3 | 8 → 9 | 35.68 → 36.47 | +0.79 |
| ALGS S30 | 144 | 8 | 22 → 22 | 33.45 → 33.75 | +0.30 |
| Separate hand captures | 16 | 0 | 3 → 3 | 35.73 → 35.73 | 0 |

The E-District swap alone gained 28.18 pp on that match. Excluding E-District leaves +0.30 pp across 180 matches and no additional hits. At R4 the observed future score averaged 99.44%: most available center positions were already open under this mask. The R4-only bonus rarely changed the winner.

## Historical check by season and population

For each transition rotate the actual center and all later centers 180° about the previous center. This preserves step lengths and nesting but may put the control in mountains or off-map. It is a deliberately simple contrast, not a valid random shortlist. Values below are actual minus opposite future scores in pp.

| Cohort | n | R3 | R4 |
|---|---:|---:|---:|
| Public S30 split 1 | 121 | +20.64 | +11.36 |
| Public S30 split 2 | 258 | +12.40 | +14.64 |
| Public S31 split 1 | 177 | +18.96 | +14.80 |
| Public S31 split 2 | 49 | +23.18 | +7.85 |
| ALGS S30 Y6 split 2 | 144 | +22.13 | +12.82 |
| Hand | 16 | +12.78 | +10.05 |

Actual validation R3 scored 89.37% vs 66.98% opposite, winning 145, tying 19 and losing 29. This separates real rings from crude alternatives far better than it separates already plausible paths. It does not identify the server algorithm.

## Definitions and safeguards

Open means inside the 1355 grid and outside the static mountain mask, not guaranteed playable. No new invalid-zone layer, minimum playable percentage or R6 assumption. Use frozen per-map candidate radii for both observed and proposed paths; round disk radii and sampled positions to pixels.

1. Destination: open center indicator for each proposed R3–5.
2. Corridor: open share at 16 equally spaced interior points between centers.
3. Compression: fraction of each shrinking disk still open, not absolute area.
4. Future: at R4 average the open indicator over the disk of possible R5 centers (radius R4 minus R5). At R3 average the product of R4-center openness and that R4 score over possible R4 centers. Uniform grid offsets, no added paths. This is a terrain proxy, not an estimated game probability.
5. Reverse: start at each path's own R5 open fraction and penalize absolute differences at R4 and R3. Actual R5 enters only historical diagnostics and scoring. Reverse columns in the observation table are negative absolute differences × 100. Future and reverse have no independent R5 feature; both still affect the chosen R5.

Add 0.5 times each applicable score to within-shortlist standard-deviation-scaled confidence; scarce uses −0.5. Separately tune one rule per map with stage weights 0, ±0.25, ±0.75 (425 settings/map), maximizing complete hits then overlap then minimizing absolute weights. Public S31 split 1 chose WE destination R3 −0.75, SP compression R4 −0.75, ED compression R5 +0.25. No retuning on archive. Generator (8,192) and top 50 unchanged; candidate arrays checked against frozen files, picks locked before scoring and replay-verified. Local manifest SHA-256: a826f11ff9baca7ed48900a975ae0b5aeeb82ba989330957c268111a76431e17.

765 complete matches. S30 Public reference and S31 split 1 development appear in historical tables only. Archive combines later Public with ALGS (112 Pro League, 32 Playoffs); map and source rows overlap. No E-District ALGS or Broken Moon test. Source and season are confounded. Historical validation is separate from tuning but reused across studies. Paired match percentile bootstrap (5,000 draws, seed 700; NA below ten), no multiple-comparison correction. R3-only is an exploratory comparison, not a confirmed win. Retest it unchanged on new matches against stronger selectors. Aggregate tables only; private match data excluded.
