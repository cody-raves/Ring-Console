# R3 experiments — not deployed

Use Python with NumPy and SciPy. From ring-console/tools run
`python -B -m unittest test_destination_probe`. The public checkout
does not contain the private replay archive or harness. The two scripts
with replay entry points require that harness. The standalone destination
predictor takes prior same-map history shaped (n, 5, 3), pairs (m, 2, 3)
and independent reference calls (m, 3), each circle (x, y, radius) on
the 1355 pixel panel. No query targets are required.

S31 retrospective results, mean circle IoU per measured R3. Prior-only
Public + eligible S30 tournament bank. Controls: combined field on WE,
combined plus side ranking on SP. These are exploratory comparisons on
repeatedly inspected data, not prospective validation.

| Candidate | Population | Reference | Trial |
| --- | --- | ---: | ---: |
| Multimodal expected overlap | Both, 159 | 71.25% | 68.82% |
| Reverse late bearings | Both, 159 | 71.25% | 70.36% |
| Destination ranking | WE, 79 | 74.55% | 74.49% |
| Destination ranking | SP, 80 | 67.99% | 68.50% |

Destination ranking learns which historical centers tend to recur,
excluding each training path from its own candidates. It rotates the
reference only with at least two reachable examples. More distant
centers are downweighted, not forbidden; travel and radius are preserved.
SP hits at 80% rose from 32 to 34, misses below 30% stayed at 8.
Removing the largest three improvements left +0.27 points. Both SP
hand games fell back to the reference. The private forecast harness
records this SP alternative separately on new pre-reveal trials.
No candidate changes Pages or the default predictor.

## Outward-only extension

Six forward-ray intersection variants lost ground on both maps in S31.
An alternative based on the orientation of nearby R2 and R3 centers
helped WE but not SP. The exploratory combination uses this correction
on WE and destination ranking on SP. Only for outward headings, extend
the travel by up to half the remaining room, with stronger adjustment
farther from map center and farther from known R2 examples.

| R3 cases | Reference | Heading only | Travel only | Combined | ≥80% before → after | <30% before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed archive (590) | 68.71% | 68.75% | 68.88% | 68.91% | 221 → 225 | 37 → 37 |
| S31 (159) | 71.25% | 71.62% | 71.37% | 71.75% | 70 → 72 | 10 → 10 |
| S31 Split 2 (36) | 74.83% | 75.55% | 74.90% | 75.63% | 17 → 20 | 1 → 1 |
| Separate gameplay (10) | 67.22% | 67.49% | 67.68% | 67.95% | 3 → 3 | 1 → 1 |

S31 is included in mixed; Split 2 is included in S31. The earlier Public
and ALGS cases use compact forecasts, with earliest Public whole-path
leave-one-out. S31 and gameplay use the combined reference described
above. All 600 forecast circles passed radius and containment checks.
The S31 paired bootstrap interval for the difference was −0.09 to
+1.05 points (5,000 draws). It does not correct for model selection.
The private replay harness is required for outward_probe.py, axes_probe.py
and fan_probe.py. These experiments do not change any blind locks.

SP sensitivity check: the R3 destination gain over side ranking remained
positive with coordinate-based 5, 10 and 30 folds and leave-one-out.
Grouping R2 centers in 20 px cells for five folds scored 67.72% before
and 68.25% after on the 80 SP S31 paths. This is not an independent test.

### Measurement noise and late-round transfer

The private harness now saves outward_r3_v1 for new blind R3 comparisons
only, alongside the older calls. It matched the experiment on 159 S31
and 10 gameplay inputs. No existing prediction was backfilled.

outward_stress.py recomputes both forecasts with each R1 and R2 center
coordinate independently shifted by a uniform −2 to +2 px, leaving radii
and answers fixed. Seed 427, five paired repeats, not new matches:
S31 71.22% → 71.73% averaged over repeats; hand 67.30% → 68.13%.
This tests coordinate sensitivity, not screenshot detection accuracy.

late_outward_probe.py transfers only the distance rule, using measured
parents and same-round historical neighbors. Across 590 mixed paths,
R4 fell 50.06% → 49.99% and R5 fell 44.53% → 44.37%. R5 severe
misses rose from 165 to 175. No late-round switch. The two probes
require the same private harness as outward_probe.py.
