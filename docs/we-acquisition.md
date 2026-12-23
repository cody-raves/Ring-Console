# Limited capture budget: which games to prioritize?

Private replay we_acquisition. Remove the immediately preceding public
split from the eligible history, hold tournaments fixed, then restore ten
games. S31 split 1 draws from 85 S30 split 2 games; S31 split 2 draws from
59 S31 split 1 games. Hand replay draws from 20 S31 split 2 games.
Random is the mean of twelve seeded samples without replacement.
Gap selects the farthest uncovered parent; coverage maximizes additional
Gaussian coverage of candidate locations (40 px scale). No target rings or
test coordinates enter selection. The shared=True variant uses only R2 to
pick the same ten games for all phases. This compares policies, not new
model weights or a forecast of the value of future games.

| S31 (79), mean IoU % | None | Random 10 | Gap 10 | Coverage 10 | Shared R2 coverage 10 | All |
|---|---:|---:|---:|---:|---:|---:|
| R3 |71.91|72.45|72.43|72.45|72.45|74.97|
| R4 |43.61|44.25|43.62|44.64|44.81|47.91|
| R5 |46.03|46.44|47.29|47.24|46.86|48.26|

Shared R2 coverage vs random on hand: R3 67.33 vs 67.52, R4 50.13 vs
49.41, R5 49.24 vs 49.17. Shared R2 coverage lost to random on every
phase on S31 split 2 alone. No consistent selection win. One of twelve
random R3 subsets reached 80.15% on those 20 matches; choosing it after
seeing scores would be leakage. Keep complete sequences when possible,
including repeat areas. Do not exclude blind cases based on coverage.
