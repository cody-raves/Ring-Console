# World's Edge: conditional vectors and joint movement

Same retrospective groups and frozen controls as [the audit](we-phase-audit.md).
Changes are in mean IoU percentage points. A hit means at least 80% IoU,
a severe miss less than 30%. Mixed includes S31 and development.

| Test | Hand | S31 | Mixed | Mixed hit / severe changes |
|---|---:|---:|---:|---:|
| R3 origin correction conditional on strength and angle | +0.07 | +0.05 | -0.01 | +1 / 0 |
| R4 local overlap optimization | +0.07 | +0.85 | +0.25 | +5 / +1 |
| R5 guarded geometric median | +0.15 | +0.01 | +0.11 | 0 / -5 |

No promotion. R4 lost two of three hand hits. R5 improved from 82 to 77
severe archive misses, but the S31 paired bootstrap interval for mean change
was -0.68 to +0.66 points. Across 16 S31 perturbations (2 px center, 1 px
radius SD) mean severe counts fell 18.88 to 18.38 but hits fell 6.50 to 4.94.
These are repeated measurements, not additional games.

The compact grid uses a synthetic radial approach at each cell. Adding back
the difference between measured and synthetic approach forecasts improved
R4 hand by 3.76 points but lost 0.13 mixed. R5 gained 0.62 mixed at the
cost of six extra severe misses; R3 lost 0.04 mixed. Do not globally restore
the difference. Inspect why similar parent positions produce divergent next
centers before fitting another blanket adjustment.

Private replay modules: alpha_gate, bravo_joint, charlie_joint,
charlie_stress and we_pair_delta (control, half, full, negative half).
