# Ending-first decision: keep the controls

Mean next-circle IoU %, Season 31. Each row uses the actual two previous rings.
The hindsight columns use the measured **R5** radius and center (not R6), with
0 or 40 px synthetic center error averaged over 72 bearings, projected into
the parent. Nudge the forecast toward containing that R5 and enforce legality.
The last two columns instead use historical R5 locations by 50 px Gaussian
weighting or nearest parent, and a historical radius ratio.

|Map / target|Control|Hindsight|+40 px|Weighted|Nearest|
|---|---:|---:|---:|---:|---:|
|WE 3 (79)|74.97|79.09|78.57|74.96|73.92|
|WE 4 (79)|47.91|70.27|61.29|45.63|48.65|
|SP 3 (80)|68.57|72.96|72.81|68.56|67.76|
|SP 4 (80)|55.41|71.16|62.09|48.64|54.97|

Neither blind variant improves any mixed mean. WE R4 nearest increases S31
severe misses from 22 to 24 and falls from 46.26 to 44.50 on 306 Atlas paths.
Hindsight is neither a performance claim nor a bound. It cannot prove generation order.

Reversal probe: a greater than 90 degree turn (using map center before R1)
is associated with further turns, particularly SP R3 (33/58 vs 21/226).
No tested adjustment improved mixed mean on any phase. Shared movement vectors
can induce dependence. This is a proxy, not the guide's exact rule.

Diagnostic: greedily pair distinct Atlas paths in ascending order of maximum
center separation over the two input rings, at most 25 px each on a 1355 panel,
no path reuse per target. Actual next circles overlap below 50% in WE
7/43, 48/76, 54/85 and SP 8/37, 27/57, 46/86 (R3 through R5).
Nearby is not identical; the fixed tolerance is larger relative to later rings.
Not an irreducible error estimate. Next gate: prospectively test WE R3 on new
matches before further tuning. See tools/end_precision.py and tools/reversal_probe.py
under ring-console (private replay environment required).
