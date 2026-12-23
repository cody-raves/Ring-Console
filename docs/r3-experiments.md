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
