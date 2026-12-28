# Genesis Timing 01: does knowing when to favor short R5 pulls help?

## Protocol before choosing or grading

[Short Pull 01](genesis-shortpull-01.md) changed both strength and
timing. Its 203 paths are spent. Read back that exact Genesis fit
and the existing Arbiter, Evidence and finalist rules. No refit,
adjustment of map thresholds, promotion or use of blind, live,
protected, reserved or quarantined records.

- Use R1–4 only. Same 513 disks (R5 radius half R4), same 45
  finalists, same Arbiter scores, lowest global candidate ID on ties.
  Add **2 ln(1.5) × (0.5 − fractional travel)** to every candidate
  score either always or only when Genesis forecasts a probability
  of short travel strictly above the corresponding development
  rate (WE 388/843, SP 240/777). Otherwise the conditional arm
  uses the unchanged Arbiter score. No other change. Short means
  center travel below 75% of available room, not a server rule.
- **Primary:** conditional minus always-double first-pick wins at
  disk IoU ≥ .80 on the new bank below, including uncovered games.
  Report exact two-sided paired McNemar, hit difference in points,
  rescues/losses, Wilson rates and mean IoU. Require more hits,
  p < .05 and no drop in mean IoU to support timing. Show paired
  percentile intervals from 10,000 whole-game resamples (seed 51345);
  use the exact test for the decision. By-map, unchanged Arbiter,
  switch-off subset and additional panels are descriptive only.
  No pooling or retries. Seal choices publicly before grading.
- A high forecast must give identical rankings. A low or equal
  forecast must restore frozen Arbiter. Check reversed columns,
  independent disk overlaps and linked receipts.

## Sources, credits and exclusions

**Primary, new historical bank.** Credit
[243002142 / apex-ring-predictor](https://github.com/243002142/apex-ring-predictor/blob/2671f7e13184e8fe7d4f9ab5d1b6b67f7654645a/js/ring-bank.js)
and its [documented source](https://github.com/243002142/apex-ring-predictor/blob/2671f7e13184e8fe7d4f9ab5d1b6b67f7654645a/README.md)
apex.xiaoshuiguai.cn, ALGS. Read numeric data only. This is
anonymous, not proof of event independence. Before registration
of this plan, inspected metadata, schedules and opening geometry,
not R5 centers or rankings. Of 284 entries, 98 WE and 111 SP.
Require ≥10 exact unique opening controls per map against pooled
[ichang22 circles@1](https://github.com/ichang22/Apex-Ring-Prediction/tree/626ba90717610f71eae26cbff8eb64f11cbc8631/apex_data)
and [Ge1sT0327](https://github.com/Ge1sT0327/ALGS-circle-prediction-project);
the opening check found 21 WE and 15 SP. All near controls excluded.

Use the bank's 16,384 grid directly scaled to 1,355, actual
radii and exact stage linkage. WE 4370 or 4825 then 2367/1457/728/364;
SP 4493, 4894 or 4974 then 2407/1284/642/321. Allow two raw units
rounding, finite in-range integer circles and nesting within
1 + √2 raw units. Exclude both sides within 6 joint R1–2 center
pixels to any peer or previous archive, across profiles/builds.
Include all openings in [BoYanZh](https://github.com/BoYanZh/Apex-Ring-Searcher/tree/dd02fb44a6306c9415e9cc3e78860b689b0161f6/src/lib/assets)
and Placement as vetoes, including the separate Bo profiles never
used for validation. Reuse [Genesis Motion](genesis-motion-01.md#credit-and-sources)
reference checks and credits. No later coordinates to select entries.

**Two separate historical checks** on [Placement](https://placement.gg/rings/)
(Overstat, Apex Legends Status, ALGS; via [akilatrades](https://github.com/akilatrades/apex-algs-model/blob/4eb0a5cbd3afdc43afc0940dcb4836a315882dd0/data/rings/ring_sequences.txt)).
Reproduce the prior WE 26,500 and SP 31,000/30,500 opening rosters.
Keep their [eastiro](https://github.com/eastiro/apex-ring-lab/tree/235150fd2a923b9b21ed74448441763165eebd88/data)
projection, alias, known identity, estimated-position, profile,
registration, bounds and 4 px nesting rules. Exclude all new bank
neighbors too. Use only these two previously ungraded subsets:

1. Peer-only exclusions: build full same-map connected components
   at ≤6 joint opening px across all profiles. Every member must
   pass all non-peer checks. Select only the smallest original
   Genesis Motion SHA-256 key per non-singleton component.
2. [WintryWind7](https://github.com/WintryWind7/ApexRingLab/tree/7f7f2e1d14592db926782333e5f52debd11626d4)
   proximity as the sole exclusion: isolated Placement records
   near an anonymous R3-only source. These may have prior R3
   exposure; treat as a stress check only, not fresh matches.

Fix all rosters before checking R3–5. Never replace a failure.
Profile transfer is historical, not new-season validation.
[Faxer07](https://github.com/Faxer07/Ring-PredictV1-Apex/blob/0c7f083813258ce87521fae1dd1cbdb9c8be6cd7/README.md#L106-L186)
inspired earlier reverse geometry. [Further credits and upstream
receipts](genesis-shortpull-01.md#attribution-and-inputs).
Aggregate results only; no upstream code or weights imported.

Bank SHA-256: `7330ee3fa553b5d4c38c27b4c05c40fa4e07b4f379375419e36ff6c3042c8f89`.

Genesis fit SHA-256: `667c7b43ca31eecd8c2ebe4ff1100181879d37666faa4d999ec6354279140383`.

Arbiter SHA-256: `4ea01b08003536808838b4b48547bccbe8b079a0cd5c4a304c66a51f62812c5d`.

## Implementation freeze

All 16 synthetic tests passed. The original fitted model receipt and
map thresholds reproduced without fitting. Recovered 4,190 previous
WE/SP Placement keys for the full opening check. For clarity, every
component member must pass all non-peer **opening** checks. Only the
fixed representative then advances to the later geometry checks.

Code, input versions and settings SHA-256: `a610ec0eec242d0c3dad7de805f6f5a02f54e1c296138d242e3bcefb26f67de7`.

## Intake before forecasts

| Source | WE | SP | Total |
| --- | ---: | ---: | ---: |
| Primary bank | 70/98 | 85/111 | 155 |
| One representative per qualifying component | 6 | 36 | 42 |
| R3-exposed stress only | 8 | 217 | 225 |

All 54 bank exclusions were opening overlaps. The nearest retained
bank opening to a prior reference was 6.37 px on WE, 6.08 px on SP.
There are no stable bank IDs; matches count as new by geometry.
The 4,190 prior WE/SP Placement openings replayed by key and XY.
Of 52 non-singleton components, 42 cleared all non-peer vetoes
(87 rows before choosing representatives). No retained Placement
key or known alias overlaps the earlier pool. No later geometry
failures, replacements or scoring at intake. Prefixes and R5
outcomes are stored separately.

Intake SHA-256: `4a4f55c1e46339a9df1aaf3f1013d1124e7f518cf769d0cea6ce84af19bc6129`.

## Forecast seal before scoring

2026-12-28 20:54:44.289117 UTC. The intake and all rankings replayed.
Conditional vs always changes the top choice in **3/155** primary
records (70 on, 85 off). Neither other panel changes a top choice.
The minimum possible two-sided exact p is .25 even if all three
disagreements favor one method. This panel cannot establish
superiority. The grading rule and all denominators stand.

Prediction SHA-256: `77112edd1455fffad399f940d741d0d98d950d9402a1b9f094ab36af9bcac7fc`.

## Results: timing did not add first-pick wins

[Forecast seal](https://github.com/cody-raves/Ring-Console/commit/e4b0faf96f9af03e0a26592a59d82e308423bc21).
The two arms hit on **the same 21 of 155** new historical paths.
Neither hit on any of the three changed picks. There were no rescues
or losses relative to always double. The timing rule did not meet
the registered test; this is not a demonstration of equivalence.

| Primary bank | First IoU ≥ .80 | Wilson 95% | Mean IoU | WE | SP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen Arbiter | 20/155 (12.90%) | 8.51%–19.09% | 40.77% | 4/70 | 16/85 |
| Always double | 21/155 (13.55%) | 9.04%–19.82% | 42.97% | 5/70 | 16/85 |
| Genesis timed | 21/155 (13.55%) | 9.04%–19.82% | 42.49% | 5/70 | 16/85 |

Conditional minus always: 0.00 percentage points in hit rate
(exact two-sided p = 1); −0.48 points in mean IoU (paired bootstrap
95% interval −1.18 to 0.00). With no discordant hits, resampling
observed pairs gives [0, 0] for the hit difference by construction.
That interval cannot bound the differential on unseen data.

### Why the methods agreed

- Genesis identified a difference in travel: R5 pulled short on
  35/70 (50.0%) above the map threshold versus 20/85 (23.5%)
  otherwise. AUC .707; Brier .209 vs .223 for map rates alone.
- On 70 bonus-on paths the two orders were identical by design
  (4 hits). On 85 bonus-off paths both hit 17 times. Switching off
  changed some ranks in all 85 but the top choice in just three
  (two WE, one SP). The constant arm had 40.11% mean overlap on
  those three vs 15.20% for the timed arm.
- There was at least one 80% candidate in 155/155 full grids and
  146/155 shortlists. Neither number is first-pick accuracy.

### Separate checks, not pooled into the primary comparison

| Panel | Timed | Always | Top choices changed | Rescues / losses | Mean IoU, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Placement component representatives | 4/42 | 4/42 | 0 | 0 / 0 | 36.56% |
| Placement R3-exposed stress | 22/225 | 22/225 | 0 | 0 / 0 | 38.42% |

Neither panel provided a disagreement for testing timing.

### Exploratory follow-up, not part of the primary test

Across the 134 timed misses, **70** full grids had a winning angle
at the distance already chosen; the other 64 required a different
distance on the grid. In 44 of those 70 cases at least one such
angle was still in the 45 finalists; in 26 all such angles had
been filtered out. For comparison, 68 of the constant arm's
134 misses had a same-distance solution. This is hindsight
availability only. A travel-only offset cannot change the relative
ranking of any two candidates at exactly the same travel distance.
These findings suggest checking angle retention and ordering within
a distance separately, not changing the current predictor.

Independent scalar and vector calculations agreed to within 1e-9
on all 216,486 disk overlaps and exactly on hit labels. Intake,
forecasts and grade reproduced their hashes. All three panels are
now spent. No frozen weights changed and no live scores were added.

Grade SHA-256: `e99a91660a2b854674188b90154c450a4c369add826ce3f72428d3ef561ca4a0`.
