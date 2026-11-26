'use strict';
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const mediaRevision = name => clips[name]?.revision ? `?v=${clips[name].revision}` : '';
const picture = name => `assets/images/${clips[name]?.asset||name}.webp${mediaRevision(name)}`;
const movie = name => `assets/videos/${clips[name]?.asset||name}.mp4${mediaRevision(name)}`;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let benchmarkData = null;
const modal = $('#media-dialog');
let modalTrigger = null;

const clips = {
 'pick-place': {title:'Pick-pass-place',category:'HOUSEHOLD',subtitle:'Objects in a tabletop scene',speed:'Source speed unspecified'},
 'laundry': {title:'Laundry unloading',category:'HOUSEHOLD',subtitle:'Household manipulation',speed:'Source labeled 4×'},
 'bottle-cap': {title:'Screw a bottle cap',category:'DEXTEROUS',subtitle:'Object and cap manipulation',speed:'Source speed unspecified'},
 'spray-bottle': {title:'Use a spray bottle',category:'DEXTEROUS',subtitle:'Handheld tool manipulation',speed:'Source speed unspecified'},
 'material-loading': {title:'Workpiece loading',category:'FACTORY',subtitle:'Material handling',speed:'Source labeled 5×'},
 'optical-module': {title:'Optical module insertion and removal',category:'FACTORY',subtitle:'Precision manipulation',speed:'Source labeled 4×'},
 'tea-sequence': {title:'Make tea / sequence excerpt',speed:'Source speed unspecified'},
 'tea-scoop': {title:'Make tea / scoop tea leaves',speed:'Source labeled 2×'},
 'tea-water': {title:'Make tea / pour water',speed:'Source labeled 2×'},
 'tea-pour': {title:'Make tea / pour tea',speed:'Source labeled 2×'},
 'tea-unseen-spoon': {title:'Make tea / unseen spoon',speed:'Source labeled 2×'},
 'tea-alt-pour': {title:'Make tea / different setting',speed:'Source labeled 2×'},
 'tea-unseen-pot': {title:'Make tea / unseen teapot',speed:'Source labeled 2×'},
 'image-actions': {title:'Vision–action supervision',speed:'Source labeled 2×',generated:true},
 'image-diversity': {title:'Image-derived supervision / diverse examples',speed:'Source speed unspecified',generated:true}
};
function notice(text='Media could not be loaded. Please try again.') {
 $('#notice').textContent=text;$('#notice').hidden=false;clearTimeout(notice.timer);notice.timer=setTimeout(()=>{$('#notice').hidden=true;},5000);
}
function deferLoad(video) {
 let changed=false;
 video.querySelectorAll('source[data-src]').forEach(s=>{s.src=s.dataset.src;delete s.dataset.src;changed=true;});
 if(changed)video.load();
}
function muteByDefault(video) { video.defaultMuted=true;video.muted=true; }
function play(video) {
 deferLoad(video);
 return video.play().catch(e=>{if(!['AbortError','NotAllowedError'].includes(e.name))notice();});
}
function whenNearViewport(element, initialize) {
 const observer = new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting) return;
  observer.disconnect();
  initialize();
 }, {rootMargin:'300px 0px'});
 observer.observe(element);
}
function setVideo(video,id,start=false) {
 video.pause();muteByDefault(video);video.removeAttribute('src');video.replaceChildren();
 if (clips[id]?.hasPoster === false) video.removeAttribute('poster');
 else video.poster=picture(id);
 const source=document.createElement('source');source.type='video/mp4';source.dataset.src=movie(id);video.append(source);video.setAttribute('aria-label',clips[id]?.title||'Constructed action supervision');video.load();if(start)play(video);
}
function pauseAll(except=null){$$('video').forEach(v=>{if(v!==except)v.pause();});}
$$('video').forEach(video=>{muteByDefault(video);video.addEventListener('error',()=>{if(video.currentSrc)notice();});});
function formatValue(value){const s=Number(value).toFixed(2);return s.endsWith('00')?s.slice(0,-1):s.endsWith('0')?s.slice(0,-1):s;}
function formatResult(row){return formatValue(row.value)+(row.reported_uncertainty===undefined?'':` ± ${Number(row.reported_uncertainty).toFixed(2)}`);}

// Render chart details immediately instead of waiting for a browser-native SVG title.
const chartTooltip=document.createElement('div');chartTooltip.id='chart-tooltip';chartTooltip.className='chart-tooltip';chartTooltip.setAttribute('role','tooltip');chartTooltip.hidden=true;
chartTooltip.innerHTML='<strong></strong><dl><div><dt class="tooltip-metric"></dt><dd class="tooltip-value"></dd></div><div><dt>Model size</dt><dd class="tooltip-size"></dd></div></dl>';document.body.append(chartTooltip);
let tooltipTarget=null;
function hideChartTooltip(){chartTooltip.hidden=true;tooltipTarget?.removeAttribute('aria-describedby');tooltipTarget=null;}
function positionChartTooltip(event,group){
 const bounds=group.getBoundingClientRect();const pointer=event.type.startsWith('pointer');const x=pointer?event.clientX:bounds.left+bounds.width/2;const y=pointer?event.clientY:bounds.bottom;
 const width=chartTooltip.offsetWidth,height=chartTooltip.offsetHeight;const left=Math.max(12,Math.min(x+14,innerWidth-width-12));const top=y+height+26>innerHeight?Math.max(12,y-height-12):y+14;
 chartTooltip.style.left=`${left}px`;chartTooltip.style.top=`${top}px`;
}
function showChartTooltip(event,group,benchmark,row){
 hideChartTooltip();tooltipTarget=group;group.setAttribute('aria-describedby','chart-tooltip');const success=benchmark.metric.startsWith('Success');
 chartTooltip.querySelector('strong').textContent=row.model;chartTooltip.querySelector('.tooltip-metric').textContent=success?'Success rate':benchmark.metric;
 chartTooltip.querySelector('.tooltip-value').textContent=formatResult(row)+(success?'%':'');chartTooltip.querySelector('.tooltip-size').textContent=row.reported_size_b===null?'Not reported':row.reported_size_b.toFixed(1)+'B';
 chartTooltip.hidden=false;positionChartTooltip(event,group);
}
document.addEventListener('scroll',hideChartTooltip,true);addEventListener('resize',hideChartTooltip);document.addEventListener('keydown',event=>{if(event.key==='Escape')hideChartTooltip();});

// One large comparison at a time gives every source model a readable permanent label.
let activeBenchmark='libero';let chartRequest=0;
let activeProtocol=null;
let activeFigureMetric=null;
const compactBenchmark=matchMedia('(max-width:600px)');
let benchmarkViewOverride=null;
function updateBenchmarkView(){
 const table=(benchmarkViewOverride||(compactBenchmark.matches?'table':'chart'))==='table';
 const surface=$('#chart-surface'),results=$('#benchmark-table');if(!surface||!results)return;
 surface.hidden=table;results.hidden=!table;
 const hint=$('.chart-mobile-hint');if(hint)hint.hidden=table;
 $$('[data-benchmark-view]').forEach(button=>button.setAttribute('aria-pressed',String((button.dataset.benchmarkView==='table')===table)));
 hideChartTooltip();
}
compactBenchmark.addEventListener('change',()=>{benchmarkViewOverride=null;updateBenchmarkView();});
function renderBenchmarkTable(benchmark, figureMetric){
 const success=figureMetric ? figureMetric.value_field==='success_rate' : benchmark.metric.startsWith('Success');
 const details=benchmark.detail_columns||[];
 const rows=figureMetric
  ? [...benchmark.rows].sort((a,b)=>b[figureMetric.value_field]-a[figureMetric.value_field]||a.model.localeCompare(b.model))
  : benchmark.rows;
 const columns=figureMetric ? [figureMetric] : [...details,{label:details.length?'Avg.':success?'Success rate':benchmark.metric}];
 const header=columns.map(column=>`<th scope="col"${figureMetric&&figureMetric.id===column.id?' aria-sort="descending"':''}>${column.label}</th>`).join('');
 const best=details.map(column=>Math.max(...rows.map(row=>row[column.key])));
 $('#benchmark-table').innerHTML=`<table${details.length?' class="benchmark-table-wide"':''}><caption class="sr-only">${benchmark.title}: ${benchmark.setting||'model comparison'}</caption><thead><tr><th scope="col">Model</th><th scope="col">Size (B)</th>${header}</tr></thead><tbody>${rows.map(row=>`<tr${row.ours?' class="ours"':''}><th scope="row">${row.model}</th><td>${row.reported_size_b===null?'—':row.reported_size_b.toFixed(1)}</td>${details.map(({key},index)=>{
  const value=formatValue(row[key])+'%';
  return `<td>${row[key]===best[index]?`<strong>${value}</strong>`:value}</td>`;
 }).join('')}<td>${figureMetric ? formatValue(row[figureMetric.value_field]) : formatResult(row)}${success?'%':''}</td></tr>`).join('')}</tbody></table>`;
}
function currentComparison(){
 const benchmark=benchmarkData.benchmarks.find(b=>b.id===activeBenchmark);
 const protocol=benchmark.protocols?.find(p=>p.id===(activeProtocol||benchmark.default_protocol));
 return protocol?{...benchmark,...protocol}:benchmark;
}
function benchmarkHeadline(benchmark){
 const metric=benchmark.figure_metrics?.[0];
 return {
  value: metric ? benchmark.ours[metric.value_field] : benchmark.ours.value,
  percent: metric ? metric.value_field==='success_rate' : benchmark.metric.startsWith('Success'),
 };
}
function benchmarkSummaryText(benchmark){
 const {value,percent}=benchmarkHeadline(benchmark);
 const metric=benchmark.figure_metrics?.[0]?.label||benchmark.metric;
 const note=benchmark.summary_note;
 return `${benchmark.title}, ${benchmark.ours.model}: ${formatValue(value)}${percent?'%':''} ${metric}`+(note&&note.toLowerCase()!==metric.toLowerCase()?`; ${note}`:'');
}
function protocolControls(benchmark){
 if(!benchmark.protocols)return '';
 const groups=[...new Set(benchmark.protocols.map(p=>p.training))];
 return `<div class="benchmark-protocols" role="tablist" aria-label="RoboTwin training and evaluation settings">${groups.map(group=>{
  const protocols=benchmark.protocols.filter(p=>p.training===group);
  return `<div class="benchmark-protocol-group" role="presentation"><h4>${protocols[0].training_label} training:</h4><div class="benchmark-protocol-row" role="presentation">${protocols.map(p=>`<button type="button" role="tab" id="protocol-${p.id}" data-protocol="${p.id}" aria-controls="benchmark-protocol-panel" aria-label="${p.training_label} training, ${p.evaluation_label} ${formatValue(p.ours.value)}%"><span>${p.evaluation_label}</span><strong>${formatValue(p.ours.value)}<small>%</small></strong></button>`).join('')}</div></div>`;
 }).join('')}</div>`;
}
function metricControls(benchmark){
 if(!benchmark.figure_metrics)return '';
 return `<div class="benchmark-protocols"><div class="benchmark-protocol-group"><h4 id="comparison-metric-label">Comparison metric:</h4><div class="benchmark-protocol-row benchmark-metric-row" role="group" aria-labelledby="comparison-metric-label">${benchmark.figure_metrics.map(metric=>`<button type="button" data-figure-metric="${metric.id}" aria-controls="benchmark-protocol-panel"><span>${metric.label}</span><strong>${formatValue(benchmark.ours[metric.value_field])}${metric.value_field==='success_rate'?'<small>%</small>':''}</strong></button>`).join('')}</div></div></div>`;
}
function renderCharts(id=activeBenchmark){
 if(!benchmarkData)return;hideChartTooltip();activeBenchmark=id;const b=benchmarkData.benchmarks.find(x=>x.id===id);
 activeProtocol=null;
 activeFigureMetric=null;
 $$('[data-benchmark]').forEach(button=>{const active=button.dataset.benchmark===id;button.classList.toggle('active',active);button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});
 $('#benchmark-grid').setAttribute('aria-labelledby','benchmark-tab-'+id);
 $('#benchmark-grid').innerHTML=`<article class="benchmark-feature"><div class="benchmark-feature-heading"><div><h3>${b.title}</h3><p class="benchmark-setting"></p></div><div class="benchmark-view-switch" role="group" aria-label="Comparison display"><button type="button" data-benchmark-view="chart" aria-controls="chart-surface">Figure</button><button type="button" data-benchmark-view="table" aria-controls="benchmark-table">Table</button></div></div>${protocolControls(b)}${metricControls(b)}<div id="benchmark-protocol-panel"><p class="chart-mobile-hint">Swipe sideways to inspect model labels. Select a name or marker to highlight it.</p><div class="chart-surface" id="chart-surface"></div><div class="benchmark-table" id="benchmark-table" tabindex="0" aria-label="Model comparison table" hidden></div></div></article>`;
 $$('[data-benchmark-view]').forEach(button=>button.addEventListener('click',()=>{benchmarkViewOverride=button.dataset.benchmarkView;updateBenchmarkView();}));
 $$('[data-figure-metric]').forEach(button=>button.addEventListener('click',()=>{activeFigureMetric=button.dataset.figureMetric;renderComparison();}));
 if(b.protocols){
  const buttons=$$('[data-protocol]');
  buttons.forEach(button=>button.addEventListener('click',()=>{
   activeProtocol=button.dataset.protocol;renderComparison();
  }));
  $('.benchmark-protocols').addEventListener('keydown',event=>{
   const current=buttons.indexOf(document.activeElement);if(current<0)return;
   const offsets={ArrowRight:1,ArrowLeft:-1,ArrowDown:3,ArrowUp:-3};
   let next=event.key==='Home'?0:event.key==='End'?buttons.length-1:event.key in offsets?Math.max(0,Math.min(buttons.length-1,current+offsets[event.key])):null;
   if(next===null)return;event.preventDefault();buttons[next].focus();buttons[next].click();
  });
 }
 renderComparison();
}
async function renderComparison(){
 hideChartTooltip();const b=currentComparison();const request=++chartRequest;
 const setting=$('.benchmark-setting');setting.textContent=b.kind==='bar'?'Agent-assisted systems':(b.protocols||b.figure_metrics||b.setting==='Presentation aggregate')?'':b.setting;setting.hidden=!setting.textContent;
 const panel=$('#benchmark-protocol-panel');
 if(b.protocols){
  panel.setAttribute('role','tabpanel');panel.setAttribute('aria-labelledby','protocol-'+b.id);
  $$('[data-protocol]').forEach(button=>{const active=button.dataset.protocol===b.id;button.classList.toggle('active',active);button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});
 }
 const figureMetric=b.figure_metrics?.find(metric=>metric.id===activeFigureMetric)||b.figure_metrics?.[0];
 const figure=figureMetric?.figure||b.figure||`assets/figures/${b.id}-labeled.svg`;
 $$('[data-figure-metric]').forEach(button=>{
  const active=button.dataset.figureMetric===figureMetric?.id;
  button.classList.toggle('active',active);
  button.setAttribute('aria-pressed',String(active));
 });
 renderBenchmarkTable(b,figureMetric);updateBenchmarkView();
 const surface=$('#chart-surface');surface.setAttribute('aria-label',`${b.title}${b.setting ? ", " + b.setting : ""}: model size comparison`);
 surface.innerHTML=`<img src="${figure}" alt="${b.title} model size comparison" width="1340" height="610">`;
 try{
  const response=await fetch(figure);if(!response.ok)throw new Error('figure unavailable');const xml=new DOMParser().parseFromString(await response.text(),'image/svg+xml');if(request!==chartRequest)return;
  const svg=document.importNode(xml.documentElement,true);svg.removeAttribute('width');svg.removeAttribute('height');svg.setAttribute('role','group');svg.setAttribute('aria-label',`${b.title}: ${svg.querySelectorAll('[id^="model-"]').length} named models`);$('#chart-surface').replaceChildren(svg);
  const referenceValue=svg.dataset.referenceValue;
  const figureBenchmark=referenceValue==='success_rate'?{...b,metric:'Success rate (%)'}:b;
  const figureRows=referenceValue==='success_rate'
   ? b.rows.map(row=>({...row,value:row.success_rate}))
   : b.rows;
  function clearHighlight(){
   svg.classList.remove('has-highlight');
   svg.querySelectorAll('.highlight-model').forEach(group=>group.classList.remove('highlight-model'));
   hideChartTooltip();
  }
  figureRows.forEach((row,index)=>svg.querySelectorAll(`#model-${index},#marker-${index}`).forEach(group=>{
   group.setAttribute('role','button');group.setAttribute('tabindex','0');group.setAttribute('aria-label',`${row.model}: ${formatResult(row)} ${figureBenchmark.metric}; model size ${row.reported_size_b===null?'not supplied':row.reported_size_b.toFixed(1)+' billion'}`);
   function highlight(event){
    clearHighlight();
    svg.classList.add('has-highlight');
    svg.querySelectorAll(`#model-${index},#marker-${index}`).forEach(match=>match.classList.add('highlight-model'));
    showChartTooltip(event,group,figureBenchmark,row);
   }
   group.addEventListener('pointerenter',highlight);
   group.addEventListener('pointermove',event=>{if(tooltipTarget===group)positionChartTooltip(event,group);});
   group.addEventListener('pointerleave',clearHighlight);
   group.addEventListener('focus',highlight);
   group.addEventListener('blur',clearHighlight);
   group.addEventListener('click',highlight);
   group.addEventListener('keydown',event=>{
    if(event.key==='Enter'||event.key===' '){event.preventDefault();highlight(event);}
   });
  }));
  if(innerWidth<700&&!surface.hidden)surface.scrollLeft=(surface.scrollWidth-surface.clientWidth)/2;
 }catch(error){if(request===chartRequest)notice('The figure is available, but its interactive labels could not be loaded.');}
}
whenNearViewport($('#benchmarks'), () => {
 fetch('assets/data/benchmarks.json').then(response=>{if(!response.ok)throw new Error('Chart source unavailable');return response.json();}).then(data=>{
  benchmarkData=data;data.benchmarks.forEach(b=>{
   const button=document.createElement('button');button.id='benchmark-tab-'+b.id;button.dataset.benchmark=b.id;button.setAttribute('role','tab');button.setAttribute('aria-controls','benchmark-grid');
   const headline=benchmarkHeadline(b);
   button.innerHTML=`<span>${b.title}</span><strong>${formatValue(headline.value)}${headline.percent?'<small>%</small>':''}</strong>`+(b.summary_note?`<small class="benchmark-summary-note">${b.summary_note}</small>`:'');
   if(b.summary_note)button.setAttribute('aria-label',benchmarkSummaryText(b));
   button.addEventListener('click',()=>renderCharts(b.id));$('#benchmark-selector').append(button);
  });renderCharts();
 }).catch(()=>{notice('The benchmark source could not be loaded. Please reload the page.');$('#benchmark-grid').innerHTML='<img class="full-width" src="assets/charts/benchmark-overview-labeled.svg" alt="Benchmark overview">';});
});

// Muted small-window playback is automatic while a preview is visible.
const previewVisibility=new Map();
function canPreview(video){return !document.hidden&&!modal.open&&!reducedMotion.matches&&!video.hidden&&video.getClientRects().length;}
function resumeVisiblePreviews(){previewVisibility.forEach((visible,video)=>{if(visible&&canPreview(video))play(video);});}
const previewObserver=new IntersectionObserver(entries=>{entries.forEach(entry=>{previewVisibility.set(entry.target,entry.isIntersecting);if(entry.isIntersecting&&entry.target.preload==='auto')deferLoad(entry.target);if(!entry.isIntersecting||!canPreview(entry.target))entry.target.pause();else play(entry.target);});},{threshold:.2});
function observePreview(video){muteByDefault(video);video.loop=true;video.playsInline=true;video.autoplay=!video.classList.contains('teaser-video')&&!reducedMotion.matches;video.addEventListener('play',()=>{if(!canPreview(video))video.pause();});previewObserver.observe(video);}
$$('.teaser-video').forEach(video => {
 if (!document.documentElement.classList.contains('cinematic')) {
  video.poster = video.dataset.poster;
  observePreview(video);
 }
});observePreview($('#sequence-video'));
$$('.generalization-grid video').forEach(observePreview);
$$('[data-teaser-index]').forEach(button=>button.addEventListener('click',()=>{
 const index=Number(button.dataset.teaserIndex);$$('[data-teaser-index]').forEach(b=>{const active=b===button;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
 $$('.teaser-cell').forEach((cell,i)=>{const active=i===index;cell.classList.toggle('is-active',active);cell.hidden=!active;const video=cell.querySelector('video');if(!active)video.pause();else if(!reducedMotion.matches&&!modal.open&&!document.hidden)play(video);});
}));
$('.teaser-tabs').addEventListener('keydown',event=>{
 const buttons=$$('[data-teaser-index]');const index=buttons.indexOf(document.activeElement);if(index<0)return;let next=index;
 if(event.key==='ArrowRight')next=(index+1)%buttons.length;else if(event.key==='ArrowLeft')next=(index+buttons.length-1)%buttons.length;else if(event.key==='Home')next=0;else if(event.key==='End')next=buttons.length-1;else return;
 event.preventDefault();buttons[next].focus();buttons[next].click();
});
// Real-world clips and their gallery controls are initialized by real-world.js.

const dataTabs = $$('.data-tabs [role="tab"]');
dataTabs.forEach(tab => {
 tab.addEventListener('click', () => {
  dataTabs.forEach(otherTab => {
   const active = otherTab === tab;
   otherTab.setAttribute('aria-selected', String(active));
   otherTab.tabIndex = active ? 0 : -1;
   document.getElementById(otherTab.getAttribute('aria-controls')).hidden = !active;
  });
 });
});

function initDataVideoWall(area) {
 const kind = area.dataset.videoWall;
 const wall = area.querySelector('.data-video-wall-scroll');
 const previous = area.querySelector('[data-wall-direction="previous"]');
 const next = area.querySelector('[data-wall-direction="next"]');
 function syncArrows() {
  const remaining = wall.scrollWidth - wall.clientWidth;
  previous.disabled = wall.scrollLeft <= 1;
  next.disabled = wall.scrollLeft >= remaining - 1;
 }
 for (const [arrow, direction] of [[previous, -1], [next, 1]]) {
  arrow.addEventListener('click', () => wall.scrollBy({
   left: direction * wall.clientWidth * .8,
   behavior: reducedMotion.matches ? 'instant' : 'smooth'
  }));
 }
 wall.addEventListener('scroll', syncArrows, {passive: true});
 new ResizeObserver(syncArrows).observe(wall);
 fetch(`assets/data/${kind}-data-wall.json`, {cache: 'no-cache'}).then(response => {
  if (!response.ok) throw new Error('Episode previews unavailable');
  return response.json();
 }).then(rows => {
  const previewAspect = clip => {
   const frame = clip.crop || clip;
   return frame.width / frame.height;
  };
  const aspectSums = rows.map(tiles => tiles.reduce((total, clip) => total + previewAspect(clip), 0));
  const targetAspect = Math.min(...aspectSums);
  rows.forEach((tiles, index) => {
   const row = document.createElement('div');
   row.className = 'data-video-wall-row';
   row.style.setProperty('--data-video-wall-row-scale', targetAspect / aspectSums[index]);
   tiles.forEach(clip => {
    const id = kind + '-wall-' + clip.id;
    const title = clip.title || `${clip.dataset} · ${clip.embodiment}`;
    const environment = clip.environment === 'Sim' ? 'Simulation' : 'Real robot';
    const calibration = kind === 'robot' && ['automatic', 'manual'].includes(clip.calibration)
     ? 'Auto-calibrated camera'
     : null;
    const kicker = kind === 'robot' ? environment : kind === 'imageact' ? 'ImageAct · Constructed supervision' : 'Human data';
    clips[id] = {title, asset: kind + '-wall/' + clip.id, revision: clip.revision, hasPoster: kind !== 'human'};
    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'data-video-wall-tile';
    tile.style.setProperty('--data-video-wall-aspect', previewAspect(clip));
    tile.setAttribute('aria-label', kind === 'imageact' ? `Play ${title}` : `Play ${title} episode excerpt (${[kicker, calibration].filter(Boolean).join(', ')})`);
    const video = document.createElement('video');
    video.width = clip.width;
    video.height = clip.height;
    video.preload = kind === 'robot' ? 'none' : 'auto';
    video.setAttribute('aria-hidden', 'true');
    const source = document.createElement('source');
    source.dataset.src = movie(id);
    source.type = 'video/mp4';
    video.append(source);
    tile.append(video);
    if (kind === 'robot') {
     video.poster = picture(id);
     const caption = document.createElement('span');
     caption.className = 'robot-wall-caption';
     caption.setAttribute('aria-hidden', 'true');
     for (const [className, text] of [
      ['robot-wall-environment', environment],
      ['robot-wall-dataset', clip.dataset],
      ['robot-wall-embodiment', clip.embodiment],
      ['robot-wall-calibration', calibration],
     ]) {
      if (!text) continue;
      const label = document.createElement('span');
      label.className = className;
      label.textContent = text;
      caption.append(label);
     }
     tile.append(caption);
    } else if (kind === 'imageact') {
     video.poster = picture(id);
     const {x, y, width, height} = clip.crop;
     video.style.width = `${100 * clip.width / width}%`;
     video.style.height = `${100 * clip.height / height}%`;
     video.style.left = `${-100 * x / width}%`;
     video.style.top = `${-100 * y / height}%`;
    }
    tile.addEventListener('click', () => {
     startModal(tile, title, kicker, clip.hideCaptionStrip);
     if (calibration) {
      const note = document.createElement('small');
      note.className = 'robot-calibration-label';
      note.textContent = ` (${calibration})`;
      $('#media-title').append(note);
     }
     $('#modal-video').hidden = false;
     setVideo($('#modal-video'), id, true);
    });
    row.append(tile);
    observePreview(video);
   });
   wall.append(row);
  });
  syncArrows();
 }).catch(() => {
  wall.textContent = 'Episode previews are temporarily unavailable.';
 });
}
$$('[data-video-wall]').forEach(area => whenNearViewport(area, () => initDataVideoWall(area)));

// Native dialog for source figures, plots, samples, and research clips.
function startModal(trigger,title,kicker,hideCaptionStrip=false){
 modalTrigger=trigger;hideChartTooltip();pauseAll();
 modal.classList.toggle('imageact-preview-dialog', Boolean(trigger.closest('[data-video-wall="imageact"]')));
 modal.classList.toggle('hide-caption-strip', hideCaptionStrip);
 $('#media-title').textContent=title;$('#media-kicker').textContent=kicker;
 $('#modal-video').hidden=true;$('#modal-picture').hidden=true;
 document.body.classList.add('dialog-open');modal.showModal();
}
function openVideo(id,trigger){
 const clip=clips[id];if(!clip)return;
 startModal(trigger,clip.title,clip.generated?'GENERATED SUPERVISION':clip.speed||'REAL-ROBOT RESEARCH FOOTAGE');
 $('#modal-video').hidden=false;setVideo($('#modal-video'),id,true);
}
document.addEventListener('click',event=>{
 const videoButton=event.target.closest('[data-video]');if(videoButton){openVideo(videoButton.dataset.video,videoButton);return;}
});
$('#close-media').addEventListener('click',()=>modal.close());
modal.addEventListener('click',event=>{if(event.target!==modal)return;const r=modal.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)modal.close();});
modal.addEventListener('close',()=>{
 const video=$('#modal-video');video.pause();video.removeAttribute('src');video.replaceChildren();video.load();document.body.classList.remove('dialog-open');modalTrigger?.focus({preventScroll:true});
 resumeVisiblePreviews();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseAll();else resumeVisiblePreviews();});
reducedMotion.addEventListener('change',()=>{if(reducedMotion.matches)pauseAll();else resumeVisiblePreviews();});

// Tabs and navigation are equally usable by keyboard and on narrow screens.
$$('[role="tablist"]').forEach(list=>list.addEventListener('keydown',event=>{
 const tabs=[...list.querySelectorAll('[role="tab"]')];const current=tabs.indexOf(document.activeElement);if(current<0)return;let next=current;
 if(event.key==='ArrowRight')next=(current+1)%tabs.length;else if(event.key==='ArrowLeft')next=(current-1+tabs.length)%tabs.length;else if(event.key==='Home')next=0;else if(event.key==='End')next=tabs.length-1;else return;
 event.preventDefault();tabs[next].focus();tabs[next].click();
}));
const navToggle=$('.mobile-nav-toggle');const nav=$('#navigation-links');const floatingToc=$('.floating-toc');
function closeNav(){nav.classList.remove('open');floatingToc.classList.remove('open');navToggle.setAttribute('aria-expanded','false');navToggle.setAttribute('aria-label','Open navigation');}
navToggle.addEventListener('click',()=>{const open=nav.classList.toggle('open');floatingToc.classList.toggle('open',open);navToggle.setAttribute('aria-expanded',String(open));navToggle.setAttribute('aria-label',open?'Close navigation':'Open navigation');});
nav.querySelectorAll('a').forEach(link=>link.addEventListener('click',closeNav));document.addEventListener('keydown',event=>{if(event.key==='Escape')closeNav();});
const sectionMap=[['top','#top'],['abstract','#top'],['benchmarks','#benchmarks'],['real-world','#real-world'],['diversity','#diversity'],['citation','#citation']];
let navFrame=null;
function updateNav(){navFrame=null;let current=null;sectionMap.forEach(([id,hash])=>{if(document.getElementById(id).getBoundingClientRect().top<=Math.min(220,innerHeight*.25))current=hash;});if(innerHeight+scrollY>=document.documentElement.scrollHeight-4)current='#citation';const activeSection=document.querySelector(current||'#top');const band=activeSection?.closest('.section-band,.tinted-section,.introduction-band,.paper-footer');if(band)floatingToc.style.setProperty('--toc-surface',getComputedStyle(band).backgroundColor);nav.querySelectorAll('a').forEach(link=>{const active=link.hash===current;link.classList.toggle('active',active);if(active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});}
function scheduleNav(){if(navFrame===null)navFrame=requestAnimationFrame(updateNav);}
addEventListener('scroll',scheduleNav,{passive:true});addEventListener('resize',scheduleNav);updateNav();

// The left contents panel becomes a small dismissible drawer on narrow screens.
document.addEventListener('click',event=>{if(innerWidth<1200&&nav.classList.contains('open')&&!floatingToc.contains(event.target)&&!navToggle.contains(event.target))closeNav();});
addEventListener('resize',()=>{if(innerWidth>=(document.documentElement.classList.contains('cinematic')?1000:1200))closeNav();});

// The private HTTP preview uses a gesture-triggered fallback when Clipboard API is unavailable.
const copyBibtexButton=$('#copy-bibtex');
function fallbackCopy(text){
 const active=document.activeElement;const scrollXBefore=scrollX,scrollYBefore=scrollY;const field=document.createElement('textarea');field.value=text;field.setAttribute('readonly','');field.setAttribute('aria-hidden','true');field.style.cssText='position:fixed;left:-10000px;top:0;width:1px;height:1px;opacity:0';document.body.append(field);field.focus({preventScroll:true});field.select();field.setSelectionRange(0,field.value.length);let copied=false;
 try{copied=document.execCommand('copy');}catch(error){copied=false;}
 field.remove();active?.focus({preventScroll:true});scrollTo({left:scrollXBefore,top:scrollYBefore,behavior:'instant'});return copied;
}
copyBibtexButton.addEventListener('click',async()=>{
 const text=$('#bibtex-entry').textContent;let copied=false;
 if(window.isSecureContext&&navigator.clipboard?.writeText){try{await navigator.clipboard.writeText(text);copied=true;}catch(error){copied=fallbackCopy(text);}}
 else copied=fallbackCopy(text);
 clearTimeout(copyBibtexButton.resetTimer);
 if(copied){copyBibtexButton.dataset.state='success';copyBibtexButton.querySelector('span').textContent='Copied';copyBibtexButton.setAttribute('aria-label','BibTeX copied');$('#copy-feedback').textContent='Copied to clipboard.';}
 else{const range=document.createRange();range.selectNodeContents($('#bibtex-entry'));const selection=getSelection();selection.removeAllRanges();selection.addRange(range);copyBibtexButton.dataset.state='error';$('#copy-feedback').textContent='Copy was blocked. The entry is selected; press Ctrl+C or ⌘C.';}
 copyBibtexButton.resetTimer=setTimeout(()=>{copyBibtexButton.dataset.state='';copyBibtexButton.querySelector('span').textContent='Copy BibTeX';copyBibtexButton.setAttribute('aria-label','Copy BibTeX');$('#copy-feedback').textContent='';},2500);
});
