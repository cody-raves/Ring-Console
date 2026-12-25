# Does a pull back cross the opening line?

**The remaining room was more useful for estimating how far a backward step could go than for predicting whether it would happen.** Across 193 archive paths, 278 R4/R5 opportunities started on or ahead of R2 along the R1→R2 arrow. 87 stepped backward: 71 stayed on the forward side (corrections), 16 crossed behind R2 (counter-pulls). The estimated one-step containment bound ruled out 203/278 crossings, with no observed exceptions. Of the backward steps, 58/87 were already beyond that bound. Among the remaining 29 backward steps, 16 crossed. This is not a 100% direction predictor.

Map | R4 corrections / crossings | R5 corrections / crossings | Main observation
---|---|---|---
World's Edge | 12 / 7 | 19 / 3 | Strongest conditional gains, but R5 backward-step prediction worsened.
Storm Point | 15 / 3 | 20 / 2 | Very little room left. 67 of 72 eligible R5 starts beyond the bound. Conditional R4 gain, minimal R5 change.
E-District | 2 / 1 | 3 / 0 | Only three eligible backward moves per stage. Cannot establish a pattern.

## Did it improve predictions?

Brier loss ×100 (lower is better), pooled by eligible transition, not distinct matches. All probabilities computed before revealing the target. Conditional type is evaluated only when a backward step actually happened, so **cross** is the practical pre-reveal test. Archived evaluation is historical, not fresh.

Split and task | N | Local | + axis | + length | + budget | + guard
---|---|---|---|---|---|---
Archive cross | 278 | 5.11 | 4.94 | 4.89 | 4.63 | 4.61
Archive type | 87 | 12.48 | 11.13 | 10.93 | 8.71 | 8.44
Hand cross | 20 | 3.34 | 3.86 | 4.17 | 5.14 | 5.07
Hand type | 4 | 11.38 | 14.99 | 15.04 | 21.86 | 21.65

Length added little beyond direction here. The guard alone applied to local gave 5.03 archive cross and 11.57 type (exploratory check). Do not promote the learned model: few crossings, mixed results on predicting backward motion, worse hand scores. No production changes. This tests one-step forecasts with updated observations, not R1/R2-only prediction of an entire path.

## Geometry and protocol

[Calculation](opening_budget.py) builds on the [corridor study](opening-corridor.md). Draw the perpendicular through R2; f is the projection of the most recently observed center minus R2 onto the unit opening arrow. Positive f is forward. A nested next disk can move at most current radius minus next radius. Estimate next and R5 radii from development medians only. Guard flags f above estimated one-step room + 3 map pixels. True containment is geometric; the estimated bound can fail with other schedules or measurement errors.

- Back: next step has negative projection on the opening arrow, regardless of starting side. Not a reversal relative to the most recent step.
- Cross: among starts with f ≥ 0, next center ends behind R2. Already-behind starts excluded, not counted as corrections.
- Type: among those starts that also stepped back, did the step cross? At R3 all starts are R2 so every back step crosses; there is no type distinction.

Separate fixed logistic regressions per map, stage, task and feature set. Training-only scaling, clip ±4, summed logistic loss + 5 times squared slope norm, unpenalized intercept. Single-class fallback uses (yes + 0.5)/(N + 1). Rate = development prevalence. Local = current position and distance to grid center plus latest direction, length and radial alignment for R4/R5. R3 local is position only since latest motion is the opening itself. Axis adds R1→R2 direction and alignment with radial and recent direction. Length adds raw and gap-normalized opening length. Budget adds forward position relative to next room, absolute projection and displacement relative to total room to R5, and opening-length-scaled crossing margin and total room. Guard sets crossing probabilities to zero beyond the buffered bound; unchanged for back.

556 earlier Public development paths (WE 211, SP 194, ED 151); 193 disjoint archive validation paths (49 later Public + 144 ALGS); 16 hand paths and five mixed aliases separate. Unique opening pairs within map. No ED ALGS. Predictions locked before scoring (SHA-256 0dc6f970e0296745e9790ec68acbfa480ca358eab01ee16cf20f68a15ce16ede). Previously studied cohorts, including prior containment diagnostics. No adjustment for multiple comparisons.

## Tables

Yes counts positive outcomes. Blocked / exceptions counts buffered exclusions and actual crossings among them. Gain = local minus guarded loss, positive better; paired within-row match bootstrap 95% percentile intervals, seed 288, 10,000 draws, omitted below ten. Open gain compares local to budget on unblocked starts only. Scores are losses, not percentages correct. Very sparse cells can give misleadingly narrow intervals.

### archive

Map | Ring | Task | N | Yes | Blocked / exceptions | Rate | Local | Axis | Length | Budget | Guard | Gain vs local [95%] | Open gain
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | R3 | back | 93 | 37 | — | 25.35 | 21.01 | 19.79 | 19.66 | 19.61 | 19.61 | +1.40 [+0.14, +2.67] | —
WE | R4 | back | 93 | 39 | — | 25.39 | 20.38 | 20.47 | 20.48 | 20.55 | 20.55 | -0.17 [-1.53, +1.13] | —
WE | R4 | cross | 56 | 7 | 23/0 | 11.46 | 11.87 | 10.96 | 10.69 | 10.42 | 10.42 | +1.45 [+0.12, +3.01] | 2.42
WE | R4 | type | 19 | 7 | 6/0 | 26.27 | 24.94 | 20.72 | 20.34 | 17.90 | 17.87 | +7.07 [+1.52, +13.62] | 9.98
WE | R5 | back | 93 | 40 | — | 24.73 | 22.99 | 23.48 | 23.49 | 24.34 | 24.34 | -1.36 [-3.26, +0.54] | —
WE | R5 | cross | 56 | 3 | 42/0 | 5.08 | 5.01 | 5.14 | 5.10 | 4.24 | 4.16 | +0.85 [-0.13, +2.12] | 2.66
WE | R5 | type | 22 | 3 | 16/0 | 11.78 | 12.41 | 12.73 | 12.20 | 8.20 | 7.53 | +4.89 [+2.33, +8.11] | 11.26
SP | R3 | back | 87 | 13 | — | 13.03 | 10.64 | 10.85 | 10.28 | 10.24 | 10.24 | +0.41 [-0.16, +1.03] | —
SP | R4 | back | 87 | 26 | — | 21.08 | 18.24 | 18.38 | 18.39 | 18.42 | 18.42 | -0.18 [-0.74, +0.40] | —
SP | R4 | cross | 74 | 3 | 61/0 | 3.95 | 2.73 | 2.61 | 2.66 | 2.58 | 2.56 | +0.18 [-1.48, +2.03] | 0.29
SP | R4 | type | 18 | 3 | 15/0 | 14.20 | 5.80 | 3.38 | 3.45 | 1.16 | 0.78 | +5.01 [+1.80, +9.27] | 20.13
SP | R5 | back | 87 | 31 | — | 23.33 | 20.90 | 20.34 | 20.32 | 20.55 | 20.55 | +0.35 [-0.57, +1.25] | —
SP | R5 | cross | 72 | 2 | 67/0 | 2.75 | 2.74 | 2.75 | 2.75 | 2.72 | 2.72 | +0.02 [+0.00, +0.05] | 0.24
SP | R5 | type | 22 | 2 | 19/0 | 8.72 | 8.69 | 8.77 | 8.81 | 8.64 | 8.60 | +0.09 [+0.03, +0.19] | 0.36
ED | R3 | back | 13 | 3 | — | 17.75 | 11.41 | 10.90 | 11.48 | 11.50 | 11.50 | -0.09 [-0.76, +0.54] | —
ED | R4 | back | 13 | 4 | — | 21.30 | 18.87 | 18.90 | 16.85 | 16.73 | 16.73 | +2.13 [-0.89, +5.32] | —
ED | R4 | cross | 10 | 1 | 3/0 | 9.10 | 7.28 | 7.74 | 7.73 | 7.51 | 7.50 | -0.23 [-4.07, +3.39] | -0.45
ED | R4 | type | 3 | 1 | 1/0 | 23.05 | 12.75 | 11.87 | 12.21 | 6.28 | 6.11 | — | 8.63
ED | R5 | back | 13 | 4 | — | 22.81 | 19.57 | 20.82 | 20.82 | 19.49 | 19.49 | +0.08 [-5.58, +5.14] | —
ED | R5 | cross | 10 | 0 | 7/0 | 0.18 | 0.26 | 0.24 | 0.23 | 0.54 | 0.39 | -0.13 [-0.61, +0.19] | -0.89
ED | R5 | type | 3 | 0 | 1/0 | 1.00 | 1.59 | 1.58 | 1.18 | 2.61 | 2.44 | — | -1.62

### later

Map | Ring | Task | N | Yes | Blocked / exceptions | Rate | Local | Axis | Length | Budget | Guard | Gain vs local [95%] | Open gain
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | R3 | back | 20 | 7 | — | 23.25 | 23.47 | 23.49 | 22.11 | 21.92 | 21.92 | +1.55 [-0.70, +4.05] | —
WE | R4 | back | 20 | 8 | — | 24.68 | 19.99 | 21.04 | 21.99 | 22.18 | 22.18 | -2.20 [-5.84, +1.22] | —
WE | R4 | cross | 13 | 4 | 4/0 | 27.81 | 26.96 | 25.05 | 24.18 | 23.05 | 23.05 | +3.91 [+0.16, +9.38] | 5.64
WE | R4 | type | 6 | 4 | 1/0 | 44.46 | 46.72 | 37.91 | 35.80 | 31.87 | 31.85 | — | 17.71
WE | R5 | back | 20 | 6 | — | 21.70 | 24.85 | 24.77 | 24.61 | 24.77 | 24.77 | +0.08 [-4.47, +4.99] | —
WE | R5 | cross | 12 | 1 | 9/0 | 7.78 | 7.92 | 8.21 | 8.74 | 7.76 | 7.62 | +0.30 [-1.51, +2.35] | 0.51
WE | R5 | type | 4 | 1 | 3/0 | 20.02 | 22.32 | 23.38 | 24.28 | 18.11 | 16.48 | — | 14.26
SP | R3 | back | 16 | 2 | — | 11.60 | 11.83 | 11.60 | 11.09 | 11.21 | 11.21 | +0.62 [-0.49, +1.98] | —
SP | R4 | back | 16 | 4 | — | 19.47 | 16.36 | 16.60 | 16.61 | 16.73 | 16.73 | -0.37 [-0.77, +0.06] | —
SP | R4 | cross | 14 | 0 | 9/0 | 0.42 | 0.90 | 0.26 | 0.27 | 0.40 | 0.38 | +0.52 [-0.13, +1.56] | 1.29
SP | R4 | type | 2 | 0 | 2/0 | 4.94 | 2.26 | 0.74 | 0.75 | 0.11 | 0.00 | — | —
SP | R5 | back | 16 | 7 | — | 26.67 | 23.01 | 22.84 | 22.87 | 23.44 | 23.44 | -0.43 [-2.45, +1.25] | —
SP | R5 | cross | 14 | 1 | 13/0 | 7.05 | 7.03 | 7.05 | 7.06 | 6.98 | 6.97 | +0.05 [+0.00, +0.15] | 0.69
SP | R5 | type | 5 | 1 | 4/0 | 19.12 | 18.89 | 19.10 | 19.25 | 18.83 | 18.80 | — | 0.19
ED | R3 | back | 13 | 3 | — | 17.75 | 11.41 | 10.90 | 11.48 | 11.50 | 11.50 | -0.09 [-0.76, +0.54] | —
ED | R4 | back | 13 | 4 | — | 21.30 | 18.87 | 18.90 | 16.85 | 16.73 | 16.73 | +2.13 [-0.89, +5.32] | —
ED | R4 | cross | 10 | 1 | 3/0 | 9.10 | 7.28 | 7.74 | 7.73 | 7.51 | 7.50 | -0.23 [-4.07, +3.39] | -0.45
ED | R4 | type | 3 | 1 | 1/0 | 23.05 | 12.75 | 11.87 | 12.21 | 6.28 | 6.11 | — | 8.63
ED | R5 | back | 13 | 4 | — | 22.81 | 19.57 | 20.82 | 20.82 | 19.49 | 19.49 | +0.08 [-5.58, +5.14] | —
ED | R5 | cross | 10 | 0 | 7/0 | 0.18 | 0.26 | 0.24 | 0.23 | 0.54 | 0.39 | -0.13 [-0.61, +0.19] | -0.89
ED | R5 | type | 3 | 0 | 1/0 | 1.00 | 1.59 | 1.58 | 1.18 | 2.61 | 2.44 | — | -1.62

### ALGS

Map | Ring | Task | N | Yes | Blocked / exceptions | Rate | Local | Axis | Length | Budget | Guard | Gain vs local [95%] | Open gain
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | R3 | back | 73 | 30 | — | 25.93 | 20.33 | 18.78 | 18.99 | 18.97 | 18.97 | +1.36 [-0.10, +2.80] | —
WE | R4 | back | 73 | 31 | — | 25.58 | 20.49 | 20.32 | 20.06 | 20.11 | 20.11 | +0.39 [-0.98, +1.77] | —
WE | R4 | cross | 43 | 3 | 19/0 | 6.52 | 7.30 | 6.71 | 6.61 | 6.60 | 6.60 | +0.70 [-0.34, +2.12] | 1.22
WE | R4 | type | 13 | 3 | 5/0 | 17.88 | 14.89 | 12.79 | 13.21 | 11.45 | 11.42 | +3.48 [-1.76, +10.10] | 5.15
WE | R5 | back | 73 | 34 | — | 25.55 | 22.48 | 23.12 | 23.18 | 24.23 | 24.23 | -1.75 [-3.92, +0.26] | —
WE | R5 | cross | 44 | 2 | 33/0 | 4.34 | 4.21 | 4.31 | 4.11 | 3.28 | 3.21 | +1.00 [-0.09, +2.54] | 3.25
WE | R5 | type | 18 | 2 | 13/0 | 9.94 | 10.21 | 10.37 | 9.52 | 6.00 | 5.54 | +4.67 [+1.81, +8.45] | 10.66
SP | R3 | back | 71 | 11 | — | 13.36 | 10.38 | 10.68 | 10.10 | 10.02 | 10.02 | +0.36 [-0.26, +1.06] | —
SP | R4 | back | 71 | 22 | — | 21.45 | 18.67 | 18.78 | 18.79 | 18.81 | 18.81 | -0.14 [-0.85, +0.56] | —
SP | R4 | cross | 60 | 3 | 52/0 | 4.77 | 3.16 | 3.16 | 3.22 | 3.08 | 3.07 | +0.09 [-1.93, +2.34] | -0.34
SP | R4 | type | 16 | 3 | 13/0 | 15.35 | 6.24 | 3.72 | 3.78 | 1.29 | 0.88 | +5.36 [+1.70, +9.98] | 20.13
SP | R5 | back | 71 | 24 | — | 22.57 | 20.43 | 19.78 | 19.75 | 19.90 | 19.90 | +0.53 [-0.51, +1.54] | —
SP | R5 | cross | 58 | 1 | 54/0 | 1.71 | 1.71 | 1.71 | 1.71 | 1.70 | 1.69 | +0.01 [+0.00, +0.03] | 0.13
SP | R5 | type | 17 | 1 | 15/0 | 5.66 | 5.70 | 5.73 | 5.73 | 5.64 | 5.60 | +0.09 [+0.02, +0.21] | 0.45

### hand

Map | Ring | Task | N | Yes | Blocked / exceptions | Rate | Local | Axis | Length | Budget | Guard | Gain vs local [95%] | Open gain
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | R3 | back | 9 | 7 | — | 42.10 | 34.05 | 33.69 | 37.09 | 37.06 | 37.06 | — | —
WE | R4 | back | 9 | 3 | — | 22.25 | 19.24 | 17.90 | 19.20 | 19.43 | 19.43 | — | —
WE | R4 | cross | 2 | 1 | 1/0 | 45.01 | 25.50 | 23.93 | 26.40 | 26.58 | 26.58 | — | -2.19
WE | R4 | type | 1 | 1 | 0/0 | 64.78 | 28.73 | 20.24 | 22.52 | 19.03 | 19.03 | — | 9.70
WE | R5 | back | 9 | 2 | — | 19.90 | 22.64 | 20.77 | 19.94 | 22.44 | 22.44 | — | —
WE | R5 | cross | 4 | 0 | 2/0 | 0.21 | 0.47 | 0.37 | 0.27 | 1.82 | 1.62 | — | -2.71
SP | R3 | back | 2 | 0 | — | 4.25 | 0.24 | 0.21 | 0.19 | 0.19 | 0.19 | — | —
SP | R4 | back | 2 | 0 | — | 11.23 | 2.70 | 2.50 | 2.52 | 2.26 | 2.26 | — | —
SP | R4 | cross | 2 | 0 | 2/0 | 0.42 | 0.06 | 0.01 | 0.01 | 0.00 | 0.00 | — | —
SP | R5 | back | 2 | 0 | — | 8.63 | 3.49 | 3.52 | 3.49 | 3.59 | 3.59 | — | —
SP | R5 | cross | 2 | 0 | 2/0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — | —
ED | R3 | back | 5 | 0 | — | 5.37 | 4.80 | 4.73 | 4.90 | 4.89 | 4.89 | — | —
ED | R4 | back | 5 | 1 | — | 17.24 | 22.17 | 21.21 | 21.86 | 22.93 | 22.93 | — | —
ED | R4 | cross | 5 | 0 | 1/0 | 0.48 | 2.54 | 5.39 | 5.71 | 7.66 | 7.66 | — | -6.41
ED | R4 | type | 1 | 0 | 0/0 | 5.88 | 14.52 | 37.77 | 35.46 | 66.31 | 66.31 | — | -51.79
ED | R5 | back | 5 | 2 | — | 24.09 | 23.81 | 23.79 | 24.04 | 25.80 | 25.80 | — | —
ED | R5 | cross | 5 | 0 | 3/0 | 0.18 | 0.21 | 0.17 | 0.19 | 0.79 | 0.70 | — | -1.45
ED | R5 | type | 2 | 0 | 1/0 | 1.00 | 1.13 | 0.98 | 1.09 | 1.04 | 0.64 | — | -0.03

### mixed

Map | Ring | Task | N | Yes | Blocked / exceptions | Rate | Local | Axis | Length | Budget | Guard | Gain vs local [95%] | Open gain
---|---|---|---|---|---|---|---|---|---|---|---|---|---
WE | R3 | back | 2 | 0 | — | 7.82 | 16.95 | 23.13 | 23.97 | 24.13 | 24.13 | — | —
WE | R4 | back | 2 | 2 | — | 46.58 | 42.68 | 30.93 | 32.05 | 32.18 | 32.18 | — | —
WE | R4 | cross | 2 | 1 | 0/0 | 45.01 | 44.72 | 43.63 | 43.34 | 44.49 | 44.49 | — | 0.22
WE | R4 | type | 2 | 1 | 0/0 | 34.30 | 32.97 | 26.85 | 27.04 | 28.12 | 28.12 | — | 4.84
WE | R5 | back | 2 | 1 | — | 26.35 | 25.21 | 26.01 | 26.43 | 27.26 | 27.26 | — | —
WE | R5 | cross | 1 | 0 | 0/0 | 0.21 | 0.92 | 1.49 | 2.55 | 6.92 | 6.92 | — | -6.00
SP | R3 | back | 3 | 1 | — | 23.84 | 12.81 | 11.70 | 13.68 | 13.34 | 13.34 | — | —
SP | R4 | back | 3 | 1 | — | 22.22 | 11.87 | 10.95 | 10.86 | 11.73 | 11.73 | — | —
SP | R4 | cross | 2 | 0 | 2/0 | 0.42 | 0.03 | 0.02 | 0.02 | 0.01 | 0.00 | — | —
SP | R5 | back | 3 | 0 | — | 8.63 | 8.98 | 11.63 | 11.44 | 9.59 | 9.59 | — | —
SP | R5 | cross | 2 | 0 | 2/0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | — | —
