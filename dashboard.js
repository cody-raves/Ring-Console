'use strict';
(() => {
const $ = (sel, root = document) => root.querySelector(sel);
const main = $('#main'), repo = 'https://github.com/cody-raves/Ring-Console';
const zip = repo + '/releases/download/map-captures-v1/ring-console-map-captures-v1.zip';
const esc = v => String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const nfmt = n => n.toLocaleString('en-US');
const icon = name => '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">' + ({
  map:'<path d="m3 5 6-2 6 3 6-2v15l-6 2-6-3-6 2zm6-2v15m6-12v15"/>',
  chart:'<path d="M3 3v18h18M8 16v-5m5 5V5m5 11V8"/>',
  file:'<path d="M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h5"/>',
  search:'<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
  expand:'<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  filter:'<path d="M4 6h16M7 12h10m-7 6h4"/>',
  grid:'<path d="M3 4h18v16H3zM3 9h18M3 14h18M10 9v11"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.5"/>',
  close:'<path d="m5 5 14 14M5 19 19 5"/>'
})[name] + '</svg>';
const choices = (items,value) => items.map(([id,title]) =>
  `<option value="${esc(id)}" ${String(value)===String(id)?'selected':''}>${esc(title)}</option>`).join('');
const select = (id,label,items,value) =>
  `<select id="${id}" aria-label="${label}">${choices(items,value)}</select>`;
const search = (id,label,value='') => `<label class="search">${icon('search')}<input type="search" id="${id}" aria-label="${label}" placeholder="${label}" value="${esc(value)}"></label>`;
const segments = (id,label,items,value) =>
  `<div id="${id}" class="seg" role="group" aria-label="${label}">${items.map((item,i)=>`<button aria-pressed="${i===value}">${esc(item)}</button>`).join('')}</div>`;
function wire(id,callback) {
  const btns = [...$('#'+id).querySelectorAll('button')];
  btns.forEach((b,i)=> b.onclick=()=>{
    btns.forEach(t=>t.setAttribute('aria-pressed',t===b));
    callback(i);
  });
}
const cacheKey=new URL(document.currentScript.src).search;
const read = async path => {
  const r = await fetch(path);
  if (!r.ok) throw Error(path);
  return r.text();
};
const norm = s => s.normalize('NFKD').toLowerCase().replace(/[’']/g,'').replace(/\s+/g,' ');
const matches = (s,q) => norm(q.trim()).split(' ').every(word => s.includes(word));
let reports,files,revision,frames,rings,series;
const mapNames = {WE:'World’s Edge',SP:'Storm Point',ED:'E-District'};
let match = 'WE-0003', stage = 4, study = 0, metric = 0, sample = 0;
const pageHead = (title,desc,action='') => `<div class="lead"><div><h1>${title}</h1><p>${desc}</p></div>${action}</div>`;
const link = p => repo + '/blob/' + revision + (p.startsWith('ring-console/')?'/':'/docs/') + p;
const capture = 'map-captures/rings.csv';
const pinned = ['r5-predictability.md','faxer-comparison.md','map-captures/README.md','direction-field.md','screenshot-detector-v2.md','opening-paths.md'];
const reportEntry = r => `<a class="entry" href="#report/${r.path}"><span class="tag">${esc(r.topic)}</span><span class="entry-content"><strong>${esc(r.title)}</strong><span>${esc(r.note)}</span></span><span class="meta">${r.tables? r.tables+' table'+(r.tables>1?'s':''):'Notes'}</span></a>`;
function overview(){
  const p=params();
  const index=(key,max,fallback=0)=>p.has(key)&&/^\d$/.test(p.get(key))&&+p.get(key)<=max?+p.get(key):fallback;
  match=Object.hasOwn(rings,p.get('match'))?p.get('match'):'WE-0003';
  stage=index('ring',5,5)-1;
  if(stage<0)stage=4;
  study=index('study',4);
  sample=index('sample',studies[study].ranges.length-1);
  metric=index('metric',[0,4,1,0,4][study]);
  main.innerHTML = pageHead('Ring research','Explore how Apex Legends rings move and how accurately we can predict them.',
    '<a href="#library" class="button find">'+icon('search')+' Search 90 reports</a>')+
    `<div class="panels">
    <section class="panel map">
      <div class="panel-head"><h2>${icon('map')}Ring replay</h2>
       ${select('map','Map',Object.entries(mapNames),match.slice(0,2))}
       <select id="game" aria-label="Match"></select></div>
      <div id="visual"></div>
      <div class="map-tools">${segments('stages','Show rings up to', ['R1','R2','R3','R4','R5'],stage)}
      <span id="radius" class="meta"></span></div>
    </section>
    <section class="panel benchmark" id="performance">
      <div class="panel-head"><h2>${icon('chart')}Model comparison</h2>
       ${select('study','Study',[[0,'Next ring'],[4,'R5 · V2–'+latestLabel],[1,'R5 · V1.8–1.9'],[2,'Season 31'],[3,'Direction field']],study)}</div>
      <div class="bench-body"><div id="samples"></div><div id="scores" aria-live="polite"></div></div>
    </section></div>
    <section class="shelf"><div class="line"><h2>Research highlights</h2><a href="#library">All ${reports.length} reports</a></div>
      <a class="entry latest" href="#selection"><span class="tag">R5 selection</span><span class="entry-content"><strong>Compare V2 through ${latestLabel}</strong><span>See how first picks, severe misses and backup coverage changed across ${versionCount} versions.</span></span><span class="meta">Interactive</span></a>
      <a class="entry latest" href="#hybrids"><span class="tag">R5 hybrids</span><span class="entry-content"><strong>Compare three-pick forecasts</strong><span>Explore the trade-off between first-pick accuracy, backup coverage and severe misses.</span></span><span class="meta">Interactive</span></a>
      <div class="entries">${pinned.map(p=>reportEntry(reports.find(r=>r.path===p))).join('')}</div>
    </section>
    <section class="shelf" id="discoveries"><div class="line"><h2>What the tests revealed</h2><a href="classic.html#discoveries">Original charts</a></div>
    <div class="notes"><div><h3>Can a gap predict a reversal?</h3><p>In Season 31, R3 turned more than 90° in 11 of 27 games with a gap over two pixels between the first two rings, versus 22 of 132 with smaller gaps. That difference didn’t reliably tell us which way to turn.</p></div>
    <div><h3>Do archive gains hold up?</h3><p>The direction field lifted mean overlap from 38.00% to 53.85% on 1,770 archived calls, but fell from 67.73% to 52.20% on 27 gameplay calls. Some games informed tuning. Neither set was blind.</p></div></div></section>
    <dialog id="zoom" aria-label="Expanded ring replay"><div class="line"><strong id="zoom-title"></strong><button aria-label="Close expanded map">${icon('close')}</button></div><div id="full"></div></dialog>`;
  $('#map').onchange = e => {
    match=Object.keys(rings).find(id=>id.startsWith(e.target.value)); setGames();
  };
  $('#game').onchange = e => { match=e.target.value; drawMap(); };
  $('#zoom button').onclick=()=>$('#zoom').close();
  wire('stages',i=>{stage=i;drawMap()});
  $('#study').onchange = e=>{study=+e.target.value; sample=metric=0; setupChart()};
  setGames(); setupChart();
}
function syncOverview(){
  if(!location.hash && match==='WE-0003' && stage===4 && !study && !sample && !metric)return;
  if(location.hash)save({match,ring:stage+1,study,sample,metric});
  else {
    history.replaceState(null,'','#overview');
    save({match,ring:stage+1,study,sample,metric});
  }
}
function setGames(){
  const ids=Object.keys(rings).filter(id=>id.startsWith(match.slice(0,2)));
  $('#game').innerHTML=choices(ids.map(id=>[id,id]),match);
  drawMap();
}
const colors=['#daf9ff','#5cc8ff','#ffca69','#ff92b8','#68ffd2'];
function drawMap(){
  syncOverview();
  const f=frames[match], list=rings[match], active=list[stage];
  const visible=list.slice(0,stage+1).filter(r=>r.center_x);
  const marks=visible.map(r=>{
    const x=+r.center_x, y=+r.center_y;
    return `<circle cx="${x}" cy="${y}" r="${+r.radius}" fill="none" stroke="#020e14" stroke-opacity=".55" stroke-width="10"/>
      <circle cx="${x}" cy="${y}" r="${+r.radius}" fill="${colors[r.ring-1]}" fill-opacity="${r===active?'.19':'.022'}"
       stroke="${colors[r.ring-1]}" stroke-width="${r===active?7:4}"/>`;
  }).join('');
  const dots=visible.map(r=>`<circle cx="${+r.center_x}" cy="${+r.center_y}" r="8" fill="${colors[r.ring-1]}" stroke="#0e1e24" stroke-width="3"/>`).join('');
  const path=visible.map(r=>[+r.center_x,+r.center_y].join(',')).join(' ');
  const start=Math.max(0,Math.min(435,+list[0].center_y-460));
  const title=mapNames[match.slice(0,2)]+' · '+match+' · R1'+(stage?'–R'+(stage+1):'');
  const svg=full=>`<svg class="map-img" viewBox="0 ${full?0:start} 1355 ${full?1355:920}" role="img" aria-label="${title}. Observed rings on the opening frame.">
    <image x="${+f.left_offset}" y="${+f.top_offset}" width="${+f.width}" height="${+f.height}" href="maps/${match}.webp"/>
    <rect width="1355" height="1355" fill="#06121d" opacity=".22"/>
    ${marks}<polyline fill="none" stroke="white" stroke-width="3" stroke-dasharray="9 7" points="${path}"/>${dots}
  </svg>`;
  $('#visual').innerHTML=svg(false)+`<button class="expand" aria-label="Expand map">${icon('expand')}</button>
    <a href="#data/${capture}?q=${match}" class="badge">${icon('grid')}Observed rings</a>`;
  $('.expand').onclick=()=>{
    $('#zoom-title').textContent=title;
    $('#full').innerHTML=svg(true)+'<p class="meta">Opening capture with measured overlays. '+(f.notes?esc(f.notes)+'. ':'')+'Coordinates in 1,355 px map space.</p>';
    $('#zoom').showModal();
  };
  $('#radius').textContent=active.center_x ? 'Radius '+Math.round(+active.radius)+' px · '+active.quality : 'R'+(stage+1)+' under review';
  $('#radius').setAttribute('aria-live','polite');
}
const seriesFile='r5-selection-v2-v30.csv';
// Keep the original download URL stable. The rows, not its name, define the series.
let latest, previous, latestLabel, versionCount;
function loadSeries(scores) {
  series=objects(scores);
  const ids=[...new Set(series.map(r=>r.model))];
  const additions=ids.filter(id=>!Object.hasOwn(versions,id)).sort();
  for (const [i,id] of additions.entries()) {
    if (!/^v[3-9]\d$/.test(id) || +id.slice(1)!==31+i) throw Error('Unexpected Selection version');
    const label='V'+id[1]+'.'+id[2];
    versions={[id]:[label,'Verified replay · view findings'],...versions};
  }
  const order=Object.keys(versions);
  [latest,previous]=order;
  latestLabel=versions[latest][0];
  versionCount=order.indexOf('v2')+1;
  const seen=new Set();
  for (const r of series) {
    const key=r.cohort+':'+r.model, i=cohorts.indexOf(r.cohort);
    const baseline=['faxer','guard'].includes(r.model);
    if (seen.has(key) || +r.games!==[11905,11860,13][i] || (i===0 && r.model==='faxer') ||
        !r.mean_first_iou_pct || !(+r.mean_first_iou_pct>=0 && +r.mean_first_iou_pct<=100) ||
        ['severe','top1','top3',...(baseline?[]:['top5'])].some(k=>!/^\d+$/.test(r[k]) || +r[k]>+r.games) ||
        +r.top1>+r.top3 || (baseline?r.top5!=='':+r.top3>+r.top5)) throw Error('Invalid Selection comparison');
    seen.add(key);
  }
  if (seen.size!==order.length*cohorts.length-1) throw Error('Incomplete Selection comparison');
}
function changeSummary(rows,key) {
  const [current,prior]=rows, label=versions[previous][0];
  const diff=+current[key]-prior[key];
  if(key===keys[0]) {
    return `${latestLabel} averaged ${value(current,key)} first-pick overlap, compared with ${value(prior,key)} for ${label}.`;
  }
  const what=key==='severe'?'severe misses':'top-'+key.slice(-1)+' hits';
  return `${latestLabel} recorded ${nfmt(+current[key])} ${what} in ${nfmt(+current.games)} games. `+
    (diff===0?`The count matched ${label}.`:`That’s ${nfmt(Math.abs(diff))} ${diff>0?'more':'fewer'} than ${label}.`);
}
let versions={
  v30:['V3.0','Rebuild the backups from V2.5'],
  v29:['V2.9','Lock the first two picks'],
  v28:['V2.8','Protect existing backups'],
  v27:['V2.7','Learn which backup to replace'],
  v26:['V2.6','Start with Guarded, then decide when to switch'],
  v25:['V2.5','Confirm severe-miss warnings'],
  v24:['V2.4','Learn from failure patterns'],
  v23:['V2.3','Rescue hits within the top five'],
  v22:['V2.2','Detect severe misses'],
  v21:['V2.1','Choose the landing area first'],
  v2:['V2','Let a backup take first place'],
  v19:['V1.9','Limit heat promotions to one per match'],
  v18:['V1.8','Optimize each backup · heat'],
  guard:['Guarded','Guarded Terrain 1 · three picks'],
  faxer:['Faxer V2','Native ending forecasts · three picks']
};
const cohorts=['history','paired','fresh'];
const sampleLabels=['History · 11,905','Matched · 11,860','Recent · 13'];
const keys=['mean_first_iou_pct','top1','top3','top5','severe'];
const titles=['Mean IoU','Top 1','Top 3','Top 5','Severe'];
const descriptions=['Average first-pick overlap','80%+ on pick one','80%+ within three picks','80%+ within five picks','First picks below 20%'];
const notes=[
  'The full archive includes 580 ending proxies. Choose Matched to compare Faxer on games with a forecast.',
  'All models exclude the same 45 records without a Faxer forecast. Guarded and Faxer only return three picks.',
  'These 13 previously studied games were excluded from training. They are replays, not new blind tests.'
];
const seriesRows=i=>Object.keys(versions).map(id=>series.find(r=>r.cohort===cohorts[i]&&r.model===id)).filter(Boolean);
const rate=(r,key)=>r[key]===''?null:key===keys[0]?+r[key]:100*r[key]/r.games;
const value=(r,key)=>rate(r,key)===null?'—':rate(r,key).toFixed(3)+'%';
const reportLink=id=>'#report/r5-predictability.md~r5-selection-'+id;
let hybridData;
function hybrids(){
  const {title,summary,n,rows,findings}=hybridData;
  const metrics=[['hits','Primary hits'],['top3','Top 3 hits'],['mean','Mean IoU'],['severe','Severe misses']];
  const pct=(row,key)=>(key==='mean'?row.mean:100*row[key]/n).toFixed(2)+'%';
  document.title=title+' · Ring Console';
  main.innerHTML=pageHead(esc(title),esc(summary),
    '<a class="button" href="#report/r5-predictability.md~r5-hybrid-findings">Read full findings</a>')+
    `<section aria-label="Method details">
      <div class="filters"><label for="hybrid-focus">Focus on</label>
        ${select('hybrid-focus','Focus on a method',rows.map((row,i)=>[i,row.name]),0)}
      </div>
      <dl id="hybrid-stats" aria-live="polite"></dl>
    </section>
    <h2>What changed?</h2>
    <ul class="hybrid-notes">${findings.map(text=>`<li>${esc(text)}</li>`).join('')}</ul>
    <h2 id="hybrid-title">${nfmt(rows.length)} methods · ${nfmt(n)} games</h2>
    <p class="meta">Select a column to sort. Lower is better for severe misses.</p>
    <div class="table-scroll hybrid-scroll" tabindex="0" role="region" aria-labelledby="hybrid-title">
      <table id="hybrid-table" aria-labelledby="hybrid-title">
        <thead><tr><th scope="col">Method</th>${metrics.map(([,label])=>`<th scope="col">${label}</th>`).join('')}</tr></thead>
        <tbody>${rows.map((row,i)=>`<tr data-method="${i}"><th scope="row">${esc(row.name)}</th>
          ${metrics.map(([key])=>`<td>${pct(row,key)}</td>`).join('')}</tr>`).join('')}</tbody>
      </table>
    </div>
    <a href="#selection">Explore numbered R5 versions</a>`;
  const focus=$('#hybrid-focus');
  function highlight(){
    const row=rows[focus.value];
    $('#hybrid-stats').innerHTML=metrics.map(([key,label])=>
      `<div><dt>${label}</dt><dd><strong>${pct(row,key)}</strong>
        <span>${key==='mean'?'First pick':nfmt(row[key])+' / '+nfmt(n)}</span></dd></div>`).join('');
    for(const tr of $('#hybrid-table').tBodies[0].rows)
      tr.classList.toggle('highlight',tr.dataset.method===focus.value);
  }
  focus.onchange=highlight;
  highlight();
  sortable($('#hybrid-table'));
}
function selection(){
  const p=params();
  let subset=Math.max(0,cohorts.indexOf(p.get('sample')));
  let measure=keys.includes(p.get('metric'))?keys.indexOf(p.get('metric')):2;
  main.innerHTML=pageHead(`R5 selection · V2 to ${latestLabel}`,`How often does the right circle make the shortlist? Compare all ${versionCount} versions on the same matches.`,
    `<a class="button" href="archive/files/${seriesFile}${cacheKey}" download>Download scores</a>`)+
    `<div class="filters series-tools"><a class="button" href="#hybrids">Compare hybrids</a>${segments('subset','Match sample',sampleLabels,subset)}
     ${segments('measure','Highlighted metric',titles,measure)}
     <button id="define">${icon('info')}Metrics</button></div>
    <section id="series"></section>`;
  document.title='R5 selection · V2 to '+latestLabel+' · Ring Console';
  $('#define').onclick=definitions;
  function update(){
    const key=keys[measure],rows=seriesRows(subset);
    const summary=latest!=='v30'?changeSummary(rows,key):[
      'V3.0 kept V2.9’s first pick and gained 63 net top-three hits and 18 net top-five hits over V2.9. The top-five difference was inconclusive.',
      'V3.0 had 920 fewer severe misses and 1,249 more top-three hits than Faxer. Faxer had 93 more first-pick hits.',
      'No top-three or top-five hit changed between V2.9 and V3.0. Both hit 7 of 13 at three picks and 8 of 13 at five.'
    ][subset];
    $('#series').innerHTML=`<div class="series-intro"><p>${summary}</p><p>${notes[subset]}</p></div>
      <div class="line"><h2>${descriptions[measure]}</h2><span class="meta">${measure===4?'Lower is better':'Higher is better'}</span></div>
      <div class="ranking">${rows.map(r=>{
        const [label,method]=versions[r.model],x=rate(r,key);
        const count=measure&&x!==null?nfmt(+r[key])+' / '+nfmt(+r.games):'';
        const title=r.model.startsWith('v')?`<a href="${reportLink(r.model)}">${label}</a>`:label;
        return `<div class="version-row ${r.model.startsWith('v')?'':'baseline'}">
          <strong>${title}</strong><span class="method">${method}</span>
          ${x===null?'<span class="meta">Three picks only</span>':`<svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect width="${x}" height="10"/></svg>`}
          <b>${value(r,key)}</b>${measure?`<span class="meta">${count}</span>`:''}</div>`;
      }).join('')}</div>
      <div class="line shelf"><h2>All metrics</h2><a href="#data/${seriesFile}?q=${cohorts[subset]}">View counts</a></div>
      <p>Top 1, 3 and 5 show the share of games with at least one ring at 80% overlap or better. A dash means no fifth pick.</p>
      <div class="table-scroll"><table><thead><tr><th>Model</th>${titles.map(t=>'<th>'+t+'</th>').join('')}</tr></thead>
        <tbody>${rows.map(r=>`<tr><td>${versions[r.model][0]}</td>${keys.map(k=>`<td>${value(r,k)}</td>`).join('')}</tr>`).join('')}</tbody>
      </table></div><a href="${reportLink(latest)}">Read the ${latestLabel} findings</a>`;
    sortable($('#series table'));
    save({sample:cohorts[subset],metric:key});
  }
  wire('subset',i=>{subset=i;update()});
  wire('measure',i=>{measure=i;update()});
  update();
}
// Each study keeps its own denominators. Published rounded values, not model runs.
const studies = [
  {ranges:['All rings','R3','R4','R5'],source:'report/faxer-comparison.md',label:'Next-ring comparisons'},
  {ranges:['History · 11,905','Recent · 13'],source:'report/r5-predictability.md~r5-selection-v19',label:'R5 selection V1.9'},
  {ranges:['Both maps','World’s Edge','Storm Point'],source:null,label:'Season 31 results'},
  {ranges:['Archive','Gameplay'],source:'report/direction-field.md',label:'Direction field'},
  {ranges:['History','Matched','Recent'],source:'selection',label:'Compare all versions'}
];
function setupChart(){
  const metrics=study===1||study===4?titles:study===2?['Mean IoU','80% hit rate']:[];
  $('#samples').innerHTML=segments('sample','Test subset',studies[study].ranges,sample)
   +(metrics.length ? segments('metric','Metric',metrics,metric):'');
  wire('sample',i=>{sample=i;chart()});
  if(metrics.length) wire('metric',i=>{metric=i;chart()});
  chart();
}
function chart(){
  syncOverview();
  let labels,values,subtitle,note,display;
  if(study===0){
    labels=['Locked Hybrid','Upgraded','Faxer V2'];
    values=[[69.24,68.20,61.18],[72.01,70.65,65.04],[70.48,67.71,57.00],[59.82,62.90,59.29]][sample];
    subtitle='Mean overlap · '+[60,28,21,11][sample]+' calls from '+[28,28,21,11][sample]+' matches';
    note=(sample===3?'R5 uses Faxer’s native ending.':'R3 and R4 use our projection of Faxer’s ending.')+' These include replays, not just blind calls.';
  } else if(study===4){
    const selected=seriesRows(sample).filter(r=>[latest,previous,'v25'].includes(r.model));
    const k=keys[metric];
    labels=selected.map(r=>'Selection '+versions[r.model][0]);
    values=selected.map(r=>rate(r,k));
    display=selected.map(r=>value(r,k)+(metric?' · '+nfmt(+r[k]):''));
    subtitle=descriptions[metric]+' · '+nfmt(+selected[0].games)+' games';
    note=notes[sample];
  } else if(study===1){
    labels=['V1.9 · one per match','V1.8 · heat','V1.8 · learned'];
    const total=sample?13:11905;
    values=sample ? [60.117,5,6,8,1].map(v=>[v,v,v])[metric]
                  : [[52.898,52.898,52.898],[18.29,18.29,18.29],[40.33,40.45,40.16],[53.20,53.28,52.79],[1430,1430,1430]][metric];
    if(metric===4||sample&&metric){
      display=values.map(v=>nfmt(v)+' / '+nfmt(total)); values=values.map(v=>100*v/total);
    }
    subtitle=['Average first-pick overlap','80%+ on pick one','80%+ within three picks','80%+ within five picks','First picks below 20%'][metric];
    note=sample?'Previously examined games, not a blind test. The hit counts stayed the same.':'Changing the backups left the first pick fixed. The small coverage differences were inconclusive.';
  } else if(study===2){
    labels=['Ring 3','Ring 4','Ring 5'];
    const [n,...rounds]=data[sample];
    values=rounds.map(([avg,hits])=>metric?100*hits/n:avg);
    if(metric)display=rounds.map(([,hits],i)=>values[i].toFixed(1)+'% · '+hits+'/'+n);
    subtitle=(metric?'80%+ hits':'Mean overlap')+' · '+n+' games per ring';
    note='Earlier Season 31 experiments used the outward model at R3 and the combined model at R4 and R5. These are separate from Locked Hybrid.';
  } else {
    labels=['Default','Direction field'];
    values=sample?[67.73,52.20]:[38,53.85];
    subtitle='Mean overlap · '+(sample?'27 calls from 10 matches':'1,770 calls from 590 matches');
    note='The archive gain reversed on the smaller gameplay sample. Some games informed tuning. Neither set is a blind test.';
  }
  const src=study===4?{...studies[study],source:'selection?sample='+cohorts[sample]+'&metric='+keys[metric]}:studies[study];
  $('#scores').innerHTML=`<h3>${subtitle}</h3>
    <div class="bars">${labels.map((label,i)=>`<div class="bar"><div class="line"><span>${label}</span><b>${display?display[i]:values[i].toFixed(study===1&&!metric?3:2)+'%'}</b></div>
      <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true"><rect width="${values[i]}" height="10"/></svg></div>`).join('')}</div>
    <div class="footnote"><p>${note}</p><a href="${src.source?'#'+src.source:'classic.html#performance'}">${icon('file')}${src.label}</a><button id="define">${icon('info')}Metrics</button></div>`;
  $('#define').onclick=definitions;
}
function definitions(){
  const d=document.createElement('dialog');
  d.className='definitions';
  d.innerHTML=`<div class="line"><h2>Reading the scores</h2><button aria-label="Close">${icon('close')}</button></div>
    <p><b>Overlap (IoU)</b> is the area shared by the predicted and actual circles divided by their union. Identical rings score 100%.</p>
    <p><b>Top 1, 3 or 5</b> counts a match once if any of the first 1, 3 or 5 predictions overlaps the actual ring by at least 80%. It isn’t an average or a confidence score.</p>
    <p><b>Severe</b> in R5 selection means a first pick below 20% overlap. Older experiments may use other thresholds.</p>
    <p><b>Blind calls</b> are fixed before the reveal. Replays can use previously studied matches. Compare models within the same study and sample.</p>`;
  main.append(d); $('button',d).onclick=()=>d.close();
  d.onclose=()=>d.remove();d.showModal();
}
const params = () => new URLSearchParams(location.hash.split('?')[1]);
function save(params){
  const query=new URLSearchParams(Object.entries(params).filter(([,v])=>v)).toString();
  history.replaceState(null,'',location.hash.split('?')[0]+(query?'?'+query:''));
}
function library(){
  const p=params(), topics=[...new Set(reports.map(r=>r.topic))].sort();
  main.innerHTML=pageHead('Research library','Search titles, findings and the full text of every published report.',
    '<a class="button" href="archive/catalog.json'+cacheKey+'" download="ring-console-catalog.json">Download catalog</a>')+
    `<div class="filters">${search('query','Search reports, e.g. terrain or '+latestLabel,p.get('q')||'')}
    ${select('topic','Topic',[['','All topics'],...topics.map(t=>[t,t])],p.get('topic'))}
    ${select('order','Sort order',[['','Highlights first'],['title','Title: A to Z'],['tables','Most tables']],p.get('order'))}</div>
    <div class="line result"><span id="count" role="status"></span><button id="reset">Clear filters</button></div>
    <div id="list" class="entries"></div>`;
  const q=$('#query'),topic=$('#topic'),order=$('#order');
  function update(){
    const filtered=reports.filter(r=>(!topic.value||r.topic===topic.value)&&matches(r.key,q.value));
    if(order.value==='title')filtered.sort((a,b)=>a.title.localeCompare(b.title));
    if(order.value==='tables')filtered.sort((a,b)=>b.tables-a.tables);
    $('#count').textContent=filtered.length+' of '+reports.length+' reports';
    $('#list').innerHTML=filtered.map(reportEntry).join('')||'<p>No matching reports. Try a different topic or search term.</p>';
    save({q:q.value,topic:topic.value,order:order.value});
  }
  q.oninput=topic.onchange=order.onchange=update;
  $('#reset').onclick=()=>{q.value=topic.value=order.value=''; update();q.focus()};
  update();
}
function number(s){
  const t=s.replace(/[,\s%]/g,'').replaceAll('−','-');
  if(!t||t==='—')return null;
  const a=t.split('/').map(Number);
  return a.length===2&&a[1]?a[0]/a[1]:Number(t);
}
const collator = new Intl.Collator('en',{numeric:true,sensitivity:'base'});
function cmp(a,b,sign){
  const x=number(a),y=number(b);
  if(x===null||y===null)return (x===null)-(y===null);
  return sign*(Number.isFinite(x)&&Number.isFinite(y)? x-y:collator.compare(a,b));
}
function sortable(table,doSort){
  const heads=[...table.tHead.rows[0].cells];
  heads.forEach((th,i)=>{
    const b=document.createElement('button');
    b.textContent=th.textContent;
    b.title='Sort by '+b.textContent;
    th.replaceChildren(b);
    b.onclick=()=>{
      const asc=th.getAttribute('aria-sort')!=='ascending';
      heads.forEach(h=>h.removeAttribute('aria-sort'));
      th.setAttribute('aria-sort',asc?'ascending':'descending');
      const sign=asc?1:-1;
      if(doSort) return doSort(i,sign);
      const body=table.tBodies[0];
      const vals=[...body.rows].map(row=>[row,row.cells[i].textContent.trim()]);
      body.append(...vals.sort((a,b)=>cmp(a[1],b[1],sign)).map(a=>a[0]));
    };
  });
}
function report(path,section){
  const r=reports.find(r=>r.path===path);
  if(!r)return missing();
  document.title=r.title+' · Ring Console';
  const heads=headingsFor(r.text);
  main.innerHTML=`<div class="line crumb"><a href="#library">Research library</a><a href="${link(r.path)}">Original on GitHub</a></div>
    <div class="reading"><aside><span class="tag">${esc(r.topic)}</span><p>${esc(r.note)}</p>
    ${heads.length?select('sections','On this page',[['','Jump to section'],...heads.map(h=>[h.id,(h.level>2?'· ':'')+h.title])],section):''}
    ${r.path==='r5-predictability.md'?'<p><a href="#selection">Compare Selection V2–'+latestLabel+'</a></p>':''}
    ${r.tables?'<label class="check"><input id="tables" type="checkbox">Tables only ('+r.tables+')</label>':''}
    <button id="define">${icon('info')}Metrics</button>
    ${r.tables?'<p class="meta">Select a column heading to sort a table.</p>':''}</aside>
    <article class="prose">${readReport(path,r.text,revision)}</article></div>`;
  $('.prose').querySelectorAll('table').forEach(t=>sortable(t));
  if (r.tables) {
    const toggle=$('#tables');
    toggle.checked=params().get('view')==='tables';
    toggle.onchange=()=>{
      $('.prose').classList.toggle('tables-only',toggle.checked);
      save({view:toggle.checked?'tables':''});
    };
    toggle.onchange();
  }
  $('#define').onclick=definitions;
  if(heads.length)$('#sections').onchange=e=>location.hash='report/'+path+(e.target.value?'~'+e.target.value:'')+($('#tables')?.checked?'?view=tables':'');
  if(section && heads.some(h=>h.id===section))document.getElementById(section)?.scrollIntoView();
}
// RFC-style comma separated fields: doubled quotes, multiline strings, BOM, CRLF.
function parseCSV(text){
  const rows=[]; let row=[],field='',quoted=false;
  text=text.replace(/^\uFEFF/,'');
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(c==='"'){
      if(quoted&&text[i+1]==='"'){field+='"';i++}
      else quoted=!quoted;
    } else if(!quoted&&c===','){row.push(field);field=''}
    else if(!quoted&&(c==='\n'||c==='\r')){
      if(row.length||field)rows.push([...row,field]);
      field='';row=[];if(c==='\r'&&text[i+1]==='\n')i++;
    } else field+=c;
  }
  if(row.length||field)rows.push([...row,field]);
  return rows;
}
function objects(text){
  const [keys,...rows]=parseCSV(text);
  return rows.map(row=>Object.fromEntries(keys.map((k,i)=>[k,row[i]])));
}
const kind=f=>f.path.split('.').pop().toUpperCase();
function dataView(path){
  const p=params();
  const file=files.find(f=>f.path===path);
  if(path&&!file)return missing();
  if(file)return preview(file);
  main.innerHTML=pageHead('Data explorer','Preview published data, download original files or inspect the scripts behind the results.',
     `<a href="${zip}" class="button">Map captures · 473 MB ZIP</a>`)+
    `<div class="filters">${search('query','Search filenames',p.get('q')||'')}
    ${select('format','File type',[['','All file types'],['CSV','CSV'],['JSON','JSON'],['predictor','Predictor data'],['PY','Python'],['PNG','Figures']],p.get('type'))}</div>
    <p id="count" class="meta" role="status"></p><div id="list" class="entries"></div>`;
  const q=$('#query'),type=$('#format');
  function filter(){
    const found=files.filter(f=>(!type.value||kind(f)===type.value||f.category===type.value)&&matches(norm(f.path),q.value));
    $('#count').textContent=found.length+' of '+files.length+' files';
    $('#list').innerHTML=found.map(f=>{
      const previewable=['CSV','JSON'].includes(kind(f));
      return `<a class="entry" href="${previewable?'#data/'+f.path:link(f.path)}"><span class="tag">${kind(f)}</span><strong>${esc(f.path)}</strong><span class="meta">${nfmt(f.size)} B · ${previewable?'Preview':'GitHub'}</span></a>`
    }).join('')||'<p>No files matched. Try another name or format.</p>';
    save({q:q.value,type:type.value});
  }
  q.oninput=type.onchange=filter;filter();
}
async function preview(f){
  const url='archive/files/'+f.path+cacheKey;
  if(!['CSV','JSON'].includes(kind(f)))return missing();
  const related=reports.filter(r=>r.text.includes('('+f.path+')')||r.text.includes('('+f.path.split('/').pop()+')'));
  main.innerHTML=`<div class="line crumb"><a href="#data">Data explorer</a><a href="${link(f.path)}">Original on GitHub</a></div>`+
   pageHead(esc(f.path),kind(f)+' · '+nfmt(f.size)+' bytes',`<a href="${url}" class="button primary" download>Download ${kind(f)}</a>`)+
   `<div id="preview"><p>Opening file…</p></div>
   ${related.length?'<h2 class="shelf">Related reports</h2>'+related.map(reportEntry).join(''):''}`;
  const box=$('#preview');
  try{
    const raw=await read(url);
    if(!box.isConnected)return;
    if(kind(f)==='JSON'){
      box.innerHTML='<pre></pre>';
      $('pre',box).textContent=JSON.stringify(JSON.parse(raw),null,2);
      return;
    }
    const [cols,...rows]=parseCSV(raw);
    box.innerHTML=`<div class="line filters">${search('rows','Filter rows',params().get('q')||'')}<span id="range" class="meta" role="status"></span></div>
      <div class="table-scroll"><table><thead><tr>${cols.map(c=>'<th scope="col">'+esc(c)+'</th>').join('')}</tr></thead><tbody></tbody></table></div>
      <div class="pager"><button id="prev">Previous</button><span id="page"></span><button id="next">Next</button></div>`;
    const field=$('#rows'), N=25; let page=0,filtered=rows;
    function drawRows(){
      const start=N*page;
      $('tbody',box).innerHTML=filtered.slice(start,start+N).map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('');
      $('#range').textContent=filtered.length?nfmt(filtered.length)+' of '+nfmt(rows.length)+' rows':'No matching rows';
      $('#prev').disabled=!page;
      $('#next').disabled=start+N>=filtered.length;
      $('#page').textContent='Page '+(page+1)+' of '+Math.max(1,Math.ceil(filtered.length/N));
    }
    field.oninput=()=>{
      filtered=rows.filter(row=>matches(norm(row.join(' ')),field.value));
      page=0;save({q:field.value});drawRows();
    };
    $('#prev').onclick=()=>{page--;drawRows()};
    $('#next').onclick=()=>{page++;drawRows()};
    sortable($('table',box),(i,sign)=>{
      rows.sort((a,b)=>cmp(a[i]||'',b[i]||'',sign));field.oninput();
    });
    field.oninput();
  }catch{ box.textContent='Could not preview this file. Use the download or GitHub link above.' }
}
function production(){
  const p=params();
  main.innerHTML=pageHead('Production log','Published changes, experiments and decisions, latest first.')+
    `<div class="filters">${search('query','Search changes or commit IDs',p.get('q')||'')}
    ${select('type','Change type',[['','All entries'],...[...new Set(log.map(l=>l[0]))].map(t=>[t,t])],p.get('type'))}</div>
    <p class="meta" role="status" id="count"></p><div class="entries" id="history"></div>`;
  const q=$('#query'),type=$('#type');
  function update(){
    const entries=log.filter(row=>(!type.value||type.value===row[0])&&matches(norm(row.join(' ')),q.value));
    $('#count').textContent=entries.length+' of '+log.length+' entries';
    // Bodies are the existing site’s authored markup, never user input.
    $('#history').innerHTML=entries.map(([kind,title,id,body],i)=>
      `<details ${!i?'open':''}><summary><span class="tag">${esc(kind)}</span>${esc(title)} <code>${esc(id)}</code></summary>
      <div><p>${body}</p><a href="${repo}/commit/${id}">View commit</a></div></details>`).join('')||'<p>No matching entries.</p>';
    for(const a of $('#history').querySelectorAll('a')){
      const path=a.href.split(repo+'/blob/main/docs/')[1];
      if(path&&reports.some(r=>r.path===path.split('#')[0]))a.href='#report/'+path.replace('#','~');
    }
    save({q:q.value,type:type.value});
  }
  q.oninput=type.onchange=update; update();
}
function missing(){
  main.innerHTML='<h1>Item not found</h1><p><a href="#library">Browse all published reports</a></p>';
}
function route(){
  const [tab,...bits]=location.hash.slice(1).split('?')[0].split('/');
  const [path,fragment]=bits.join('/').split('~');
  let section;
  try { section=decodeURIComponent(fragment||'') } catch { section='' }
  const name=tab==='hybrids'?'selection':tab==='report'?'library':['selection','data','library','log'].includes(tab)?tab:'overview';
  for(const a of document.querySelectorAll('nav a')){
    if(a.hash==='#'+name)a.setAttribute('aria-current','page');
    else a.removeAttribute('aria-current');
  }
  document.title='Ring Console · Apex Legends ring research';
  window.scrollTo(0,0);
  if(tab==='report')report(path,section);
  else if(tab==='selection')selection();
  else if(tab==='hybrids')hybrids();
  else if(tab==='data')dataView(path);
  else if(tab==='library')library();
  else if(tab==='log')production();
  else{
    overview();
    if(['performance','discoveries'].includes(tab))$('#'+tab).scrollIntoView();
  }
}
async function init(){
  const [catalog,topics,rs,fs,scores,hybridRows]=await Promise.all([
    read('archive/catalog.json'+cacheKey).then(JSON.parse),read('tools/topics.json'+cacheKey).then(JSON.parse),
    read('archive/files/'+capture),read('archive/files/map-captures/frames.csv'),read('archive/files/'+seriesFile+cacheKey),
    read('archive/hybrids.json'+cacheKey).then(JSON.parse)
  ]);
  loadSeries(scores);
  hybridData=hybridRows;
  revision=catalog.revision;
  const priority = path=>pinned.includes(path)?pinned.indexOf(path):99;
  reports=catalog.reports.map(({path,text})=>{
    const [topic,title,note]=topics[path];
    return {path,text,topic,title,note,key:norm([topic,title,note,path,text].join(' ')),tables:tableCount(text)};
  }).sort((a,b)=>priority(a.path)-priority(b.path));
  files=catalog.files.sort((a,b)=>Number(!a.path.startsWith('map-captures/'))-Number(!b.path.startsWith('map-captures/'))||
    Number(b.path===capture)-Number(a.path===capture)||kind(a).localeCompare(kind(b)));
  frames=Object.fromEntries(objects(fs).filter(f=>f.pair==='R1-R2').map(f=>[f.match_id,f]));
  rings={};
  for(const r of objects(rs))(rings[r.match_id]??=[]).push(r);
  window.addEventListener('hashchange',route);
  route();
}
init().catch(error=>{
  console.error(error);
  main.innerHTML='<h1>Couldn’t load the archive</h1><p><a href="./">Retry</a> · <a href="classic.html">Original findings</a> · <a href="'+repo+'/tree/main/docs">Reports on GitHub</a></p>';
});
})();
