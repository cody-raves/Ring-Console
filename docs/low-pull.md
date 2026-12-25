# Should a low confidence call switch to continue-pull?

**Keep the primary.** Switching only low calls cost 4.65 IoU points overall on Public validation and 7.13 on ALGS transfer. Low confidence marked greater difficulty on ALGS but did not consistently distinguish joint misses on Public. Two methods failing does not establish that a ring is inherently unpredictable.

[Detailed results](low-pull.csv) · [Anonymous paired data](low-pull-input.csv) · [Analysis](low_pull.py) · [Private snapshot export](low_pull_export.py)

## Paired comparison

IoU in percent, differences in percentage points. Low means ≤1 on the [unchanged indicator](confidence-four.md), not low plus medium. Rest = medium and high. A joint miss means **both** centers were more than half the actual radius from the true center. Positive differences favor switching. The last column averages over **all** calls, leaving non-low calls unchanged.

| Source / role | Games | Low / calls | Primary low | Pull low | Pull wins % | Low gain [95%] | Policy gain [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Public S31 split 1 development |177|194/531|44.23|38.91|40.21|−5.32 [−9.45, −1.40]|−1.94 [−3.42, −0.42]|
| Public S31 split 2 validation |49|62/147|49.98|38.96|35.48|−11.02 [−16.50, −5.27]|−4.65 [−7.66, −1.88]|
| ALGS S30 Pro League |112|195/336|48.84|36.94|32.31|−11.90 [−16.42, −7.41]|−6.91 [−9.55, −4.25]|
| ALGS S30 Playoffs |32|61/96|47.78|35.32|37.70|−12.46 [−22.77, −2.27]|−7.92 [−14.50, −1.80]|
| ALGS S30 combined transfer |144|256/432|48.59|36.56|33.59|−12.03 [−16.28, −7.81]|−7.13 [−9.70, −4.65]|

## Public S31 split 2 — validation

Both missed on 33.87% of low vs 34.12% of other calls. Primary IoU fell from 54.50 to 49.98; pull also fell from 43.40 to 38.96. The two positive R4 cells have just seven low calls together, and both reversed sign in development and ALGS. ED flagged 33 of 39 low, leaving only two other calls per ring.

| Map | Target | Low / calls | Primary | Pull | Pull − primary | Both miss: low / rest |
|---|---|---:|---:|---:|---:|---:|
| WE | R3 | 6/20 | 76.42 | 34.74 | -41.68 | 0.0 / 14.29 |
| WE | R4 | 3/20 | 16.33 | 36.58 | 20.26 | 66.67 / 47.06 |
| WE | R5 | 9/20 | 35.79 | 31.07 | -4.72 | 55.56 / 36.36 |
| SP | R3 | 4/16 | 63.91 | 42.6 | -21.32 | 0.0 / 16.67 |
| SP | R4 | 4/16 | 55.72 | 61.28 | 5.56 | 0.0 / 50.0 |
| SP | R5 | 3/16 | 37.96 | 33.05 | -4.91 | 33.33 / 38.46 |
| ED | R3 | 11/13 | 61.28 | 47.5 | -13.78 | 18.18 / 0.0 |
| ED | R4 | 11/13 | 40.12 | 25.21 | -14.91 | 63.64 / 100.0 |
| ED | R5 | 11/13 | 51.03 | 45.76 | -5.27 | 36.36 / 0.0 |

## ALGS S30 — separate transfer check

Both missed on 41.80% of low vs 26.14% of other calls. Primary IoU fell from 63.94 to 48.59; pull fell from 47.39 to 36.56. Joint misses increased in five of six map/ring cells. None favored switching on mean IoU. Agreement-only sensitivity without Field Grid also lost 19.95 points on low calls (87/432). No E-District ALGS data.

| Map | Target | Low / calls | Primary | Pull | Pull − primary | Both miss: low / rest |
|---|---|---:|---:|---:|---:|---:|
| WE | R3 | 37/73 | 65.74 | 43.58 | -22.16 | 24.32 / 13.89 |
| WE | R4 | 45/73 | 37.01 | 28.64 | -8.37 | 60.0 / 50.0 |
| WE | R5 | 63/73 | 43.04 | 33.86 | -9.18 | 49.21 / 60.0 |
| SP | R3 | 26/71 | 61.49 | 51.19 | -10.3 | 26.92 / 20.0 |
| SP | R4 | 36/71 | 51.59 | 34.31 | -17.28 | 30.56 / 22.86 |
| SP | R5 | 49/71 | 44.37 | 35.88 | -8.48 | 44.9 / 18.18 |

## Public S31 split 1 — development only

| Map | Target | Low / calls | Primary | Pull | Pull − primary | Both miss: low / rest |
|---|---|---:|---:|---:|---:|---:|
| WE | R3 | 8/59 | 55.91 | 34.48 | -21.43 | 37.5 / 11.76 |
| WE | R4 | 3/59 | 45.37 | 17.81 | -27.56 | 66.67 / 50.0 |
| WE | R5 | 21/59 | 29.15 | 31.4 | 2.25 | 80.95 / 44.74 |
| SP | R3 | 15/64 | 52.35 | 38.16 | -14.19 | 40.0 / 8.16 |
| SP | R4 | 3/64 | 61.35 | 18.85 | -42.5 | 33.33 / 34.43 |
| SP | R5 | 22/64 | 31.98 | 30.21 | -1.77 | 68.18 / 38.1 |
| ED | R3 | 40/54 | 61.37 | 58.74 | -2.63 | 17.5 / 7.14 |
| ED | R4 | 36/54 | 44.02 | 31.56 | -12.46 | 55.56 / 38.89 |
| ED | R5 | 46/54 | 36.38 | 38.71 | 2.33 | 60.87 / 87.5 |

## Live illustration — excluded from every table above

Three low labels from the [previous blind cohort](blind-baselines.md) plus two from the latest ED match. Mean primary 44.83 vs pull 46.30 across just five calls from three games. The latest match prompted this question; not independent confirmation. No unlabeled, medium, missing or future reveals counted here.

| Game | Target | Primary | Pull |
|---|---|---:|---:|
| ED1 | R3 |43.58|48.77|
| SP3 | R4 |56.73|8.00|
| SP3 | R5 |36.81|80.83|
| ED Heights | R3 |67.55|93.83|
| ED Heights | R4 |19.47|0.07|

## Protocol

Frozen Hybrid 2 (WE/SP) or Terrain V4 (ED), one call per actual next reveal. No fitting, selection by outcome or model changes. Use only preceding circles and locked forecasts to label a call, including recursive stability for R4/R5. Public uses agreement without Field Grid because of Public data exposure; ALGS uses trio and separately repeats agreement. Continue-pull uses the [same baseline](blind_baselines.py) as the blind study: repeat previous displacement, clamp inside parent with the existing gap buffer and primary forecast radius. Actual circle used only to score. Errors in the input are normalized by actual radius.

Public S30 splits 1/2 are prior reference, not unseen trials. Public development includes prior exposure; validation and tournament archives have been studied before. Season and source are confounded. No hand replay mixed in. PL and Playoffs are components of ALGS, not extra samples. Results weight calls equally; subgroup comparisons are descriptive, not adjusted for map mix or multiple testing. Intervals are paired percentile bootstraps of whole games within each row (4,000 draws, seed 481; omit empty denominators and suppress below ten contributing games). Tiny groups and screenshot errors warrant caution.

Run `python docs/low_pull.py` with NumPy to regenerate the summary. It verifies tier counts and mean primary IoU against the prior confidence tables. CSV includes separate stages, half-radius hit rates, low and non-low results and policy intervals. The optional exporter needs the private replay root on PYTHONPATH and as working directory. Historical data only; anonymous IDs are local to this export.
