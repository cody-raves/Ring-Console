# Is the grid limiting World’s Edge accuracy?

Private we_direct_field.py. Calculate movement at the exact measured parent
center instead of interpolating quantized grid vectors. Keep the synthetic
radial approach, median radii, terrain, historical folds and downstream
adjustments. Default isolated=True keeps the original grid for fitting
the R3 heading correction. The independent all-direct comparison changes
that fit too (replay(t,s,isolated=False)). No new blind games.

| Phase | Hand mean % | S31 mean % | Mixed mean % | Mixed hits/severe | Hindsight best of two % |
|---|---|---|---|---|---:|
| R3 |67.73 → 67.68|74.97 → 74.95|71.82 → 71.98|126/9 → 128/10|72.45|
| R4 |48.73 → 48.29|47.91 → 47.54|46.26 → 45.94|30/96 → 35/93|47.50|
| R5 |49.29 → 48.48|48.26 → 48.25|43.95 → 43.75|17/82 → 22/82|45.04|

The last column selects between the two after seeing the actual circle.
It is not a predictor or a ceiling for unrelated methods. Reject direct
replacement. R3 median center difference 0.91 px, p90 5.33 px, maximum
78.28 px. The largest change improved one match from 32.94 to 73.63%.
Its contribution alone was 0.133 points of the 0.169 mixed gain.
Using direct only for differences over 20 px scored 72.00%, but affected
only two games and was chosen after inspection. Not a deployment rule.
All-direct R3 mixed 71.94%, 129 hits, 10 severe; same decision.
