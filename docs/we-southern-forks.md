# World’s Edge R3: southern forks

Eight equal sectors by R2 bearing from the center. South means ±22.5°
from screen down. The mixed sample includes both subsets below.

| South | n | Mean IoU % | ≥80 | <30 |
|---|---:|---:|---:|---:|
| S30 split 2 and tournaments |23|65.66|6|1|
| S31 |8|57.87|2|2|
| Mixed |39|63.34|10|4|

Both S31 severe misses are here. The three S31 southern errors above
50 px needed horizontal corrections of +123, −78 and −97 px. Mean
horizontal error −2.5 px hides a 64.9 px standard deviation. One hand
game falls here, insufficient to establish a live pattern.

we_sector_residual: learn clipped errors in map or heading coordinates
on earlier replay predictions (older folds use historical cross-fitting).
The best development alternative used map coordinates and an 80 px
kernel. Mixed fell 71.82 → 71.73, hits 126 → 123, severe 9 → 11.

we_fork: shorten travel when distinct neighbors point over 120° apart.
Best development alternative (35 px, half gain) already lost in development.
Mixed 71.82 → 71.53, hits 126 → 119, severe 9 → 7. South 63.34 → 62.59
with all four severe misses retained. Reject both. No sector-specific
production tuning. Future blinded captures in this sector can test whether
the east/west split persists.
