# Does agreement identify useful reverse forecasts?

Split the eligible historical bank into three disjoint groups and estimate
R5 from the visible pair in each. Accept if all estimates are within half
the available travel to R5 of each other. Require three of five partitions
(seeds 317–321) and average the passing corrections. The partitions reuse
games, so are not independent validation sets. All rows remain in scoring.

| Phase | Hand mean % | S31 mean % | Mixed mean % | Mixed passing | Mixed hits / severe |
|---|---|---|---|---:|---|
| R3 |67.73 unchanged|74.97 unchanged at 2 decimals|71.82 → 71.81|77/306|126/9 unchanged|
| R4 |48.73 → 48.65|47.91 → 48.07|46.26 → 46.21|32/306|30/96 → 31/97|
| R5 |49.29 unchanged|48.26 → 48.49|43.95 → 44.00|7/306|17/82 → 17/81|

R3: a quarter step toward containing the predicted R5 rarely changed
the call. Testing the zero-agreement cases separately lost 0.011 points
mixed. R4: ending error median 31.6 px inside vs 52.5 outside on mixed,
but 48.4 vs 49.7 on S31. No reliable advantage. R5: repeating with
21 other partitions (620–640) left just one passing case across 306,
also the only passing S31 case. No hand cases passed either majority.
Do not deploy. No linked R6 or fresh blind outcomes.

Run we_finish_agreement as a module in the private replay environment.
The final delta is the majority rule. R3 penultimate is zero agreement.
