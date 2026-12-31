const data = [
  [159,[71.75,72],[51.69,18],[47.58,14]],
  [79,[74.97,38],[47.91,6],[46.85,6]],
  [80,[68.57,34],[55.41,12],[48.31,8]]
];
const controls = [...document.querySelectorAll('#maps button')];
function draw(index){
  const [n,...rounds] = data[index];
  controls.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  document.querySelector('#sample').textContent = n+' matches per ring';
  document.querySelector('#plot').innerHTML = rounds.map(([value,count],i)=>
    `<div class="row"><b>Ring ${i+3}</b><div class="track"><svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect width="${value}" height="10" fill="#68e6c4"/></svg></div><strong>${value.toFixed(2)}%</strong><span>${count} / ${n} hits</span></div>`).join('');
}
controls.forEach((button,i)=>button.addEventListener('click',()=>draw(i)));
draw(0);
document.querySelector('#compare').innerHTML=[[46.63,68.31],[32.66,49.37],[34.73,43.88]].map(([a,b],i)=>
  `<div class="row"><b>Ring ${i+3}</b><svg viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true"><rect width="${a}" height="8" fill="#95a8bd"/><rect y="12" width="${b}" height="8" fill="#68e6c4"/></svg><div>${a}%<br><strong>${b}%</strong></div></div>`).join('');
const log = [
 ['Research','Should heat move the first Ring 5 pick?','9810613','On 11,905 historical games, moving the center raised average overlap from 53.597% to 53.650%. Geometry alone reached 53.644%. The heat-guided moves caused 32 severe misses and prevented 9, so we kept the original pick. No live change. <a href="https://github.com/cody-raves/Ring-Console/blob/main/docs/r5-predictability.md#can-heat-improve-the-first-ring">Read the placement test</a>.'],
 ['Research','Can a heat map flag a stronger Ring 5 call?','9272932','With 1,437 top-rated calls in each comparison, average overlap rose from 70.61% to 72.38%. The hybrid heat map flagged 69 more calls above 80% overlap, but also two more below 20%. We kept the predicted circles fixed. <a href="https://github.com/cody-raves/Ring-Console/blob/main/docs/r5-predictability.md#does-the-heat-map-improve-confidence">See all four comparisons</a>.'],
 ['Research','Ring 5: when to trust the first call','7070858','Across 11,905 historical games, the first pick averaged 70.61% overlap when rated high and 45.02% when rated low. At two picks per game on average, switching between one and three hit within 20 m less often than always showing two (63.47% vs 64.32%). The live predictor is unchanged. <a href="https://github.com/cody-raves/Ring-Console/blob/main/docs/r5-predictability.md">Read the study and 100-game test</a>.'],
 ['Published','Locked Hybrid for three maps','2ccd4b4','Select Locked Hybrid for one next-ring forecast. Storm Point uses Hybrid2. World’s Edge and E-District use the upgraded model for R3 and R4, and Faxer V2 for R5. On 60 paired calls from 28 games, the hybrid averaged 69.24% overlap, upgraded 68.20% and Faxer with our early-round projection 61.18%. Includes replays; the small lead over upgraded is inconclusive.'],
 ['Research','R3: playable ground did not settle close calls','e27c766','The terrain selector sampled 192 points per candidate. Storm Point archive overlap rose from 65.79% to 66.02%, but Season 31 fell from 68.57% to 67.90% with one more severe miss. Rejected for live use.'],
 ['Testing','Storm Point R4: choosing between competing pulls','7819211','Combining three experimental adjustments raised Season 31 mean overlap from 55.41% to 56.80%. Across 284 archived matches, hits at 80% or better rose from 56 to 61 and misses below 30% fell from 65 to 60. Awaiting blind comparisons.'],
 ['Research','R3: finding an option versus choosing it','d2d6eec','Among 37 severe misses, 31 had an alternative reaching at least 30% overlap. We could identify those rescues only after the reveal. The automatic vote increased severe misses to 41.'],
 ['Research','R3: when the pull changes direction','3f98cad','The research predictor chose the wrong forward or backward direction in 90 of 590 archive matches, including 27 of 37 calls below 30% overlap. Season 31 had 13 false reversals and 8 missed reversals. Adjusting forward travel from nearby matches did not reduce the archive error count. No live change.'],
 ['Testing','Does map center deserve extra weight?','2f30164','On World’s Edge, extra origin weighting with a strong travel adjustment raised mean R3 overlap from 71.82% to 72.00%, but misses below 30% rose from 9 to 15. A conservative adjustment showed no clear Season 31 R3 gain on either map.'],
 ['Research','Do map offsets explain R3 misses?','5a004ef','Eight landmarks per map lined up within 1 px in the pilot check. A 1 px horizontal and 0.5 px vertical shift changed Season 31 mean R3 overlap by less than 0.1 percentage points on both maps. One Storm Point call moved 12.56 px. No live change.'],
 ['Testing','Storm Point R5: halfway turns','0c5b0c1','When the nearest historical pull strongly disagreed, a halfway turn improved archive overlap from 45.92% to 46.93% and cut severe misses from 84 to 77 across 284 matches. Season 31 gained only 0.36 points. Awaiting fresh comparisons.'],
 ['Testing','Storm Point R4: balance nearby examples','1e2784e','Giving less weight to clusters of nearby matches raised mean overlap from 54.14% to 54.43% across 284 games, with 56 → 60 hits at 80%. Two separate screenshot replays split one win and one loss. Experimental only.'],
 ['Research','R3: can past matches choose a vector rule?','b8704a5','Starting at map center, we tested eight directions from the first two rings. Blending the historical rule into the research forecast lowered mean overlap from 71.82% to 71.51% on World’s Edge (306) and 65.79% to 65.45% on Storm Point (284). No predictor change.'],
 ['Testing','When similar openings split apart','579f884','Seven pairs of matches had both opening centers within 10 map pixels. One Storm Point pair landed 168 pixels apart at R3. A local direction selector lost two hits at 80% on each map.'],
 ['Testing','Storm Point R3: which grid holds up?','a6713a2','The experimental 64×64 grid improved 168 of 284 archive calls versus the public-only grid. Mean overlap rose from 65.18% to 66.17%, with 91 → 100 hits at 80%. Moving to 128×128 reached 66.31% but lost 150 comparisons and added no net hits. Keeping 64×64 for blind testing.'],
 ['Research','World’s Edge R3: checking the latest split','4f8277c','Finer cells where forecasts disagree reached 79.05% mean overlap on 20 recent games but 71.97% across 306. Severe misses rose from 9 to 10 versus the experimental 64×64 grid. No live model change.'],
 ['Testing','Can four directions cover Ring 3?','20cfb79','Choosing forward/back and left/right from earlier games reduced mean overlap from 71.82% to 71.04% on World’s Edge (306) and 65.79% to 63.49% on Storm Point (284). Even picking the best of four after reveal reached only 79.17% and 74.26%. No change to the live predictor.'],
 ['Research','What matters more: direction or distance?','38f3ed6','Matching turns from map center did not improve archive overlap. In a diagnostic using the revealed R3 direction, overlap reached 88.49% on World’s Edge and 90.67% on Storm Point. Substituting only the revealed travel distance gave 73.14% and 67.91%. These are not blind forecasts.'],
 ['Testing','Should the origin move with each round?','9747f7f','Using R1 as the origin for R4 cut severe misses from 96 to 87 in 306 World’s Edge replays. Mean overlap fell from 46.26% to 45.31%. Season 31 R4 and R5 averages declined on both maps. Kept the existing forecasts.'],
 ['Research','Storm Point R3: two local corrections','9602bce','Combining a map-center adjustment with a rule for rays that miss R2 raised mean overlap from 68.57% to 69.04% in 80 Season 31 replays. Hits at 80% rose from 34 to 35. The advantage survived 16 center-noise tests on the same games. Awaiting blind validation.'],
 ['Testing','Can travel distance alone get R3 to 80%?','d1cee18','No with the current headings and radii. Even picking the best distance after reveal gave 77.35% on World’s Edge and 70.75% on Storm Point. A history-based choice between 11 forecasts scored 69.29% and 64.41%, below both research baselines.'],
 ['Research','Back to the map origin','e570ed7','Across 590 matches, R3 traveled farther when R1 and R2 nearly touched. Median travel used 95% of available room on World’s Edge and nearly 100% on Storm Point, versus 68% and 67% with clear gaps. These are travel measurements, not prediction scores.'],
 ['Testing','Whole-pixel calls: one extra hit in 306','ae97005','World’s Edge R3 mean overlap moved from 71.79% to 71.87% against the research baseline. Four calls crossed 80% upward and three slipped below. The latest 20 averaged 79.51%, but only 11 reached 80%. No live change.'],
 ['Research','Combining two direction rules','8244e21','Before rounding, the combined World’s Edge R3 estimate lifted Season 31 mean overlap from 74.97% to 75.22% in 79 matches. All three estimates scored 38 hits at 80% or better.'],
 ['Testing','How much can fixing the worst misses help?','d6afc3c','Even replacing every sub-30% R3 forecast with a perfect circle leaves Season 31 mean overlap at 76.91% on World’s Edge and 76.71% on Storm Point. This is a hindsight calculation, not a forecast.'],
 ['Testing','Long R3 pulls after a near-edge R2','702210f','On World’s Edge, adjusting direction using nearby turns raised Season 31 mean overlap from 74.97% to 75.36% (79 games). Across 306 games, hits at 80% fell from 126 to 123. Storm Point also lost four archive hits. No live change.'],
 ['Research','Do similar terrain patterns help?','2aebbd2','The terrain adjustment improved three fresh replays, but World’s Edge lost one Season 31 hit and Storm Point lost six. Those replays helped choose the adjustment and are not blind gains.'],
 ['Testing','Training on three new R3 reveals','fca532b','Adding the three measured paths reduced archive hits from 225 to 219 out of 590. Limiting the change to nearby R2 centers recovered four hits. The original blind scores remain separate.'],
 ['Testing','Which map and ring benefited?','c760702','Across 590 matches and 1,770 forecasts, we tested 18 ways to adjust direction. Only World’s Edge R4 passed all checks. S31 overlap rose from 47.91% to 48.16% (79 games), but the gain could be noise. No live change.'],
 ['Research','Six independent baselines','61bf29a','R1 and R2 are observed. Each forecast uses the last two confirmed rings. Season 31 mean overlap for R3 / R4 / R5: World’s Edge 74.97% / 47.91% / 48.26% (79); Storm Point 68.57% / 55.41% / 48.31% (80). These are research baselines, not live scores.'],
 ['Research','Should a counter-pull go straight back?','8a5c48e','Removing sideways movement from near-reversal forecasts reduced R3 mean overlap from 68.91% to 68.69% across 590 matches. Calls reaching 80% overlap fell from 225 to 217. Requiring a large gap changed only one R3 call. The live predictor is unchanged.'],
 ['Testing','Does better distance predict a better circle?','6eb006a','Adjusting travel distance increased R5 calls reaching 80% overlap from 47 to 52 across 590 matches, but mean overlap slipped from 44.53% to 44.50%. On 159 S31 matches, mean overlap fell slightly for all three rings.'],
 ['Testing','Does rounding change the forecast?','856dc1c','Rounding visible centers and using typical gameplay radii changed research overlap by less than 0.23 percentage points per ring on 159 S31 matches. Nine default R5 forecasts moved more than a quarter of the revealed radius. We kept full precision.'],
 ['Research','Archive gains, late gameplay losses','81c408c','On the same 159 S31 matches, default → research mean overlap was 47.44% → 71.75% for R3, 29.12% → 51.69% for R4 and 34.61% → 47.58% for R5. On gameplay screenshots it was 64.61% → 67.95% (10), 65.84% → 47.19% (10) and 74.89% → 48.69% (7). Some games informed tuning. We need fresh blind calls before switching.'],
 ['Testing','Green scans as post-prediction reveals','61f3132','The scoring tool now measures 15 of 16 historical screenshot pairs, up from 12. All three World’s Edge R3 scans were rejected as prediction inputs. This improves measurement coverage, not forecast accuracy. One Storm Point pair still needs manual review.'],
 ['Research','Three new prediction methods','9db80bf','Across 159 S31 matches, learning from both maps gave 66.62% R3 overlap. Working backward from possible centers gave 71.24% with a heading adjustment. Both trailed 71.75%. Using the full sequence gave 50.03% on R4 and 46.91% on R5, also below the reference.'],
 ['Testing','Blind scoring from screenshots','a523676','The private research tool measures the revealed ring after the prediction is locked. It accepted 12 of 16 historical checks. These are measurement checks, not fresh forecasts.'],
 ['Research','Do similar matches agree?','f97cbff','Voting on reachable destinations across categories scored 71.40% on S31 R3. A single similar match scored 70.77%. Neither beat the reference.'],
 ['Research','Working back from Ring 5','77b3886','Using historical R5 circles to constrain forecasts lowered S31 R3 overlap from 71.75% to 71.50%. The change stayed experimental.'],
 ['Research','Testing the gap theory','bf169af','Adjusting forecasts only for gaps over two pixels nudged S31 R3 from 71.75% to 71.81%, but cost four hits across the archive.'],
 ['Published','Full archive comparison','94f1d34','The predictor now shows replay results for the optional Direction field on 590 archived matches. The normal prediction mode is unchanged.'],
 ['Published','Direction field and Storm Point retry','707c1c9','Added an optional one-ring forecast on World’s Edge and Storm Point, plus a second detection attempt for Storm Point.']
];
document.querySelector('#entries').innerHTML = log.map(([type,title,id,body],i)=>
  `<details ${i===0?'open':''}><summary><small>${type}</small><b>${title}</b><code>${id}</code></summary><div><p>${body}</p><a href="https://github.com/cody-raves/Ring-Console/commit/${id}">View commit</a></div></details>`).join('');
const contours=document.querySelector('#contours');
for(let j=-15;j<=18;j++){
  let path='';
  for(let y=-10;y<=415;y+=3){
    const x=260+j*19+54*Math.sin(y/74+j/9)+20*Math.cos(y/30+j/6)+7*Math.sin(y/14+j/4)+2*Math.sin(y/5+j);
    path+=(path?'L':'M')+x.toFixed(1)+' '+y;
  }
  const line=document.createElementNS('http://www.w3.org/2000/svg','path');
  line.setAttribute('d',path);contours.append(line);
}
