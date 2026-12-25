# Four independent pull detectors: 50 generations each

**Splitting the four-way classifier did not establish a better predictor.** Counter-pull and continuation probabilities improved over historical frequencies, but none of the four showed a clear gain over the [previous four-way model](pull50.md). Keep the frozen predictor. These experiments predict behavior, not ring centers; no overlap improvement is claimed.

The most promising signal was **current ring location**. As a standalone family it had the lowest comparison loss of the six families for every behavior. This is a historical observation, not a replacement selected on validation. A useful next test would compare location alone with location plus each other signal on fresh matches.

## Probability quality on 621 calls from 216 separate matches

Binary Brier loss averages squared probability error for the indicated type vs all others. Lower is better. Rate is the earlier Public frequency for the same map and stage. Old is the corresponding probability from the previous locked four-way model, not its total multiclass loss. Intervals are paired 95% intervals for new minus reference loss; negative favors the new detector.

| Type | Actual | Rate | Old | New | New − rate interval | New − old interval |
|---|---:|---:|---:|---:|---|---|
| Counter-pull | 168 | 0.1960 | 0.1756 | 0.1757 | -0.0266 to -0.0141 | -0.0038 to 0.0041 |
| Center | 56 | 0.0841 | 0.0808 | 0.0830 | -0.0026 to 0.0003 | -0.0007 to 0.0053 |
| Continuation | 241 | 0.2232 | 0.1949 | 0.1933 | -0.0382 to -0.0215 | -0.0051 to 0.0020 |
| Sideways | 156 | 0.1848 | 0.1792 | 0.1815 | -0.0077 to 0.0011 | -0.0011 to 0.0055 |

## What happens when we issue alerts?

Precision is the fraction of alerts that were right. Recall is the fraction of real events caught. False positive rate is the fraction of non-events incorrectly flagged. A dash means no alerts. Different operating points are not precision comparisons at matched recall.

### Probability above the historical rate

| Detector | Hits | False alarms | Misses | Precision | Recall | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Counter-pull | 91 | 116 | 77 | 44.0% | 54.2% | 25.6% |
| Center | 26 | 110 | 30 | 19.1% | 46.4% | 19.5% |
| Continuation | 161 | 114 | 80 | 58.5% | 66.8% | 30.0% |
| Sideways | 75 | 159 | 81 | 32.1% | 48.1% | 34.2% |

This cutoff flagged more reversals than the frozen forecast, but 116 false alarms accompanied 91 hits. It found 26 centers versus one from the four-way model's top choice, but raised 110 false alarms. In 255 calls two or more detectors fired, 315 had exactly one and 51 had none.

### Probability at least 50%

| Detector | Hits | False alarms | Misses | Precision | Recall | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Counter-pull | 13 | 4 | 155 | 76.5% | 7.7% | 0.9% |
| Center | 0 | 0 | 56 | — | 0.0% | 0.0% |
| Continuation | 120 | 55 | 121 | 68.6% | 49.8% | 14.5% |
| Sideways | 3 | 1 | 153 | 75.0% | 1.9% | 0.2% |

Only 196 calls produced an alert, none conflicting. The counter-pull detector was right on 13 of 17 alerts, but missed 155 of 168 reversals. This is too small a sample to rely on that precision. No center alert reached 50%. The historical rate exceeds 50% for Storm Point R3 continuation, so a fixed 50% threshold is not always more restrictive.

### Reference: type implied by the frozen circle

| Detector | Hits | False alarms | Misses | Precision | Recall | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Counter-pull | 75 | 49 | 93 | 60.5% | 44.6% | 10.8% |
| Center | 15 | 70 | 41 | 17.6% | 26.8% | 12.4% |
| Continuation | 181 | 99 | 60 | 64.6% | 75.1% | 26.1% |
| Sideways | 56 | 76 | 100 | 42.4% | 35.9% | 16.3% |

### Reference: previous four-way model's top class

| Detector | Hits | False alarms | Misses | Precision | Recall | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Counter-pull | 79 | 101 | 89 | 43.9% | 47.0% | 22.3% |
| Center | 1 | 2 | 55 | 33.3% | 1.8% | 0.4% |
| Continuation | 195 | 174 | 46 | 52.8% | 80.9% | 45.8% |
| Sideways | 26 | 43 | 130 | 37.7% | 16.7% | 9.2% |

## Standalone signals and cumulative search checkpoints

Loss per family uses the best eligible single proposal within that family in each target, otherwise historical frequency. Conditions may use other geometric or terrain information, so these are not pure feature ablations. The final three columns allow pairs. Longer search did not consistently help.

| Campaign | Angles | Gap | Chain | Mountain | Location | Space | Gen 10 | Gen 25 | Gen 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Counter-pull | 0.1904 | 0.1942 | 0.1869 | 0.1884 | 0.1763 | 0.1921 | 0.1734 | 0.1731 | 0.1757 |
| Center | 0.0826 | 0.0830 | 0.0827 | 0.0840 | 0.0809 | 0.0839 | 0.0830 | 0.0830 | 0.0830 |
| Continuation | 0.2165 | 0.2195 | 0.2123 | 0.2164 | 0.1920 | 0.2157 | 0.1930 | 0.1934 | 0.1933 |
| Sideways | 0.1840 | 0.1850 | 0.1813 | 0.1838 | 0.1801 | 0.1859 | 0.1813 | 0.1813 | 0.1815 |

## All 36 map and ring searches

¹ Hits and false alarms use probability above the map-stage historical rate. WE = World's Edge, SP = Storm Point, ED = E-District. Each row uses the same comparison calls across all four campaigns; do not count them four times. Development positives are counts, not comparison labels.

### Counter-pull

| Map / ring | Dev positives | Actual / calls | Rate loss | Old loss | New loss | Hits / false alarms¹ | Locked rule |
|---|---:|---:|---:|---:|---:|---:|---|
| WE R3 | 15 | 39/108 | 0.2403 | 0.1890 | 0.1896 | 35 / 21 | chain0.02 100@bend + location0.02 100@straight |
| WE R4 | 15 | 35/104 | 0.2341 | 0.2102 | 0.2076 | 12 / 5 | location0.02 100@tight + mountain0.02 100@soft |
| WE R5 | 10 | 36/102 | 0.2289 | 0.2329 | 0.2291 | 6 / 15 | angles0.02 100@tight + chain0.08 100@sparse |
| SP R3 | 6 | 10/93 | 0.1093 | 0.0828 | 0.0865 | 6 / 8 | angles0.25 100@tight + location0.02 96@straight |
| SP R4 | 29 | 22/93 | 0.1809 | 0.1623 | 0.1623 | 15 / 27 | gap0.08 100@soft + location0.02 100@tight |
| SP R5 | 23 | 20/89 | 0.1743 | 0.1612 | 0.1637 | 16 / 33 | angles0.25 100@tight + gap0.08 100@soft |
| ED R3 | 3 | 3/15 | 0.1600 | 0.1614 | 0.1669 | 0 / 2 | gap0.08 100@straight + location0.02 100@bend |
| ED R4 | 7 | 2/12 | 0.1896 | 0.1864 | 0.1952 | 1 / 2 | angles0.25 100@soft + mountain0.02 100@tight |
| ED R5 | 3 | 1/5 | 0.1719 | 0.2428 | 0.2256 | 0 / 3 | angles0.08 100@tight + chain0.08 100@soft |

### Center

| Map / ring | Dev positives | Actual / calls | Rate loss | Old loss | New loss | Hits / false alarms¹ | Locked rule |
|---|---:|---:|---:|---:|---:|---:|---|
| WE R3 | 2 | 11/108 | 0.0946 | 0.0824 | 0.0941 | 6 / 16 | gap0.02 100@tight + space0.08 100@sparse |
| WE R4 | 2 | 10/104 | 0.0927 | 0.0913 | 0.0933 | 3 / 25 | gap0.02 100@switch + location0.25 100@straight |
| WE R5 | 5 | 11/102 | 0.0970 | 0.0965 | 0.0972 | 6 / 29 | gap0.08 100@tight + space0.02 100@soft |
| SP R3 | 3 | 7/93 | 0.0710 | 0.0679 | 0.0660 | 6 / 15 | gap0.08 100@soft + location0.08 100@tight |
| SP R4 | 2 | 6/93 | 0.0608 | 0.0575 | 0.0591 | 4 / 18 | angles0.25 100@outside + location0.02 100@clear |
| SP R5 | 2 | 6/89 | 0.0632 | 0.0628 | 0.0621 | 0 / 6 | angles0.02 100@outside + location0.08 100@sparse |
| ED R3 | 2 | 1/15 | 0.0629 | 0.0581 | 0.0636 | 0 / 1 | gap0.02 100@straight + location0.02 100@pressure |
| ED R4 | 0 | 2/12 | 0.1602 | 0.1623 | 0.1602 | 0 / 0 | Historical rate |
| ED R5 | 3 | 2/5 | 0.3408 | 0.3757 | 0.3407 | 1 / 0 | chain0.25 100@tight + mountain0.02 100@soft |

### Continuation

| Map / ring | Dev positives | Actual / calls | Rate loss | Old loss | New loss | Hits / false alarms¹ | Locked rule |
|---|---:|---:|---:|---:|---:|---:|---|
| WE R3 | 32 | 36/108 | 0.2299 | 0.1585 | 0.1578 | 25 / 11 | angles0.25 100@soft + location0.02 100@tight |
| WE R4 | 24 | 21/104 | 0.1641 | 0.1632 | 0.1595 | 12 / 23 | location0.08 100@tight + space0.02 100@straight |
| WE R5 | 26 | 36/102 | 0.2340 | 0.2404 | 0.2319 | 24 / 32 | angles0.02 86@soft + location0.25 100@tight |
| SP R3 | 39 | 63/93 | 0.2271 | 0.1748 | 0.1792 | 53 / 15 | location0.08 100@tight + space0.02 100@soft |
| SP R4 | 18 | 38/93 | 0.2417 | 0.2106 | 0.2107 | 25 / 14 | gap0.02 100@soft + location0.02 100@tight |
| SP R5 | 24 | 37/89 | 0.2451 | 0.2207 | 0.2209 | 17 / 12 | angles0.25 100@sparse + location0.02 100@outside |
| ED R3 | 4 | 4/15 | 0.2345 | 0.2158 | 0.2137 | 4 / 6 | gap0.08 100@clear + location0.02 100@tight |
| ED R4 | 4 | 5/12 | 0.2437 | 0.2356 | 0.2348 | 0 / 0 | angles0.25 100@bend + location0.08 100@switch |
| ED R5 | 7 | 1/5 | 0.1929 | 0.1711 | 0.1571 | 1 / 1 | angles0.02 100@bend + location0.02 100@straight |

### Sideways

| Map / ring | Dev positives | Actual / calls | Rate loss | Old loss | New loss | Hits / false alarms¹ | Locked rule |
|---|---:|---:|---:|---:|---:|---:|---|
| WE R3 | 10 | 22/108 | 0.1666 | 0.1502 | 0.1493 | 14 / 27 | chain0.02 100@pressure + location0.02 100@tight |
| WE R4 | 18 | 38/104 | 0.2387 | 0.2274 | 0.2317 | 20 / 22 | chain0.02 100@tight + space0.02 100@switch |
| WE R5 | 18 | 19/102 | 0.1521 | 0.1514 | 0.1523 | 9 / 33 | angles0.02 100@straight + space0.08 100@bend |
| SP R3 | 16 | 13/93 | 0.1204 | 0.1183 | 0.1215 | 5 / 26 | chain0.08 100@pressure + location0.08 100@straight |
| SP R4 | 15 | 27/93 | 0.2069 | 0.2164 | 0.2131 | 12 / 28 | location0.08 100@tight + mountain0.25 100@switch |
| SP R5 | 15 | 26/89 | 0.2073 | 0.1926 | 0.2027 | 14 / 21 | angles0.25 100@sparse + space0.02 100@straight |
| ED R3 | 4 | 7/15 | 0.2970 | 0.3005 | 0.3056 | 0 / 0 | chain0.02 100@sparse + location0.02 100@bend |
| ED R4 | 2 | 3/12 | 0.1904 | 0.2019 | 0.2030 | 1 / 2 | gap0.02 100@bend + location0.08 100@switch |
| ED R5 | 0 | 1/5 | 0.1607 | 0.1612 | 0.1607 | 0 / 0 | Historical rate |

## Protocol

- Four independent one-vs-rest campaigns. Center means travel at most 50% of available movement. For longer moves the unsigned turn is at most 45° for continuation, above 45° through 90° for sideways, and above 90° for counter-pull. Predictions need not sum to one.
- 4 campaigns × 9 targets × 6 concurrent workers × 50 generations × 100 evaluations = 1,080,000 evaluations. All 1,800 generation logs passed count and generation checks. Summing distinct rule specifications within each target and campaign gives 1,039,221; different specifications can give identical predictions.
- Same [historical similarities and condition definitions](pull50.md) as the earlier study. A term lists family and kernel scale, then percentage weight @ condition. Sparse means the nearest reference parent is at least 40 map pixels away. Active offsets from historical frequency are combined with total weight capped by proportional normalization. Each detector independently minimizes binary Brier loss, requiring improvement and five changed probabilities on development. Retain the frequency if only one class occurs, as for ED R4 center and ED R5 sideways. Both searches still ran all 50 generations.
- Independent histories, weights and peer exchanges per target. Seed 417 plus 100 times zero-based table row within campaign, worker index and 10,000 times type index (center 0, continuation 1, sideways 2, counter-pull 3). Alert rules fixed before scoring: exceed historical rate by more than 1e−9, or reach 0.50.
- Reference banks use earlier S30 Public matches. Development: 408 calls across 136 matches, 59 WE and 64 SP Public S31S1 and 13 ED Public S31S2. Separate comparison: later Public and ALGS matches on WE/SP plus hand captures on all three. ED has only 15 comparison matches and no invalid layer. No comparable Broken Moon paths. Check match IDs and rounded opening pairs across splits.
- All four campaigns locked before comparison. Verified hashes, reproduced development losses and checked that replacing target coordinates didn't affect locked probabilities. Intervals use 5,000 paired whole-match bootstrap resamples, seed 417. Archives have been examined before; intervals do not adjust for repeated searches or multiple comparisons. No fresh blind data, retraining or deployment.
