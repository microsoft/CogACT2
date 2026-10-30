'use strict';
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const picture = name => `assets/images/${name}.webp`;
const movie = name => `assets/videos/${name}.mp4`;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let benchmarkData = null;
const modal = $('#media-dialog');
let modalTrigger = null;

// Every clip says how it was recorded: `mode` ('autonomous' | 'teleop' | null if not confirmed) and
// playback `speed` (null if the source does not label it). Tasks marked autonomous are labelled
// "fully autonomous" in the CogACT2 demo reel; pick-place does not appear there, so it is left unset.
// `instruction` is the exact language command given to the robot; wrap target objects in **…** to highlight them.
const clips = {
 'pick-place': {title:'Pick & place',category:'HOUSEHOLD',subtitle:'Objects in a tabletop scene',mode:null,speed:null},
 'laundry': {title:'Unload a washing machine',category:'HOUSEHOLD',subtitle:'Household manipulation',mode:'autonomous',speed:'4×'},
 'bottle-cap': {title:'Screw a bottle cap',category:'DEXTEROUS',subtitle:'Object and cap manipulation',mode:'autonomous',speed:null},
 'spray-bottle': {title:'Use a spray bottle',category:'DEXTEROUS',subtitle:'Handheld tool manipulation',mode:'autonomous',speed:null},
 'material-loading': {title:'Load a conveyor',category:'FACTORY',subtitle:'Material handling',mode:'autonomous',speed:'5×'},
 'optical-module': {title:'Insert / remove an optical module',category:'FACTORY',subtitle:'Precision manipulation',mode:'autonomous',speed:'4×'},
 'tea-sequence': {title:'Tea preparation / sequence excerpt',mode:'autonomous',speed:null},
 'tea-scoop': {title:'Tea preparation / scoop tea leaves',mode:'autonomous',speed:'2×'},
 'tea-water': {title:'Tea preparation / pour water',mode:'autonomous',speed:'2×'},
 'tea-pour': {title:'Tea preparation / pour tea',mode:'autonomous',speed:'2×'},
 'tea-unseen-spoon': {title:'Tea preparation / unseen spoon',mode:'autonomous',speed:'2×'},
 'tea-alt-pour': {title:'Tea preparation / different setting',mode:'autonomous',speed:'2×'},
 'tea-unseen-pot': {title:'Tea preparation / unseen teapot',mode:'autonomous',speed:'2×'},
 'image-actions': {title:'Vision–action supervision',speed:'2×',generated:true},
 'image-diversity': {title:'Image-derived supervision / diverse examples',speed:null,generated:true},
 'full-demo': {title:'CogACT2 real-world demonstrations',speed:null,sound:true}
};
// "Autonomous · 4×", "Teleoperated", "4×", or '' when nothing is known
function recording(clip){return [clip.mode==='autonomous'?'Autonomous':clip.mode==='teleop'?'Teleoperated':null,clip.speed].filter(Boolean).join(' · ');}
// On-video tag ("AUTONOMOUS · 2×"); hidden when nothing is known about the clip
function recordingTag(id=''){const tag=document.createElement('span');tag.className='speed-tag';setRecordingTag(tag,id);return tag;}
function setRecordingTag(tag,id){const r=clips[id]?recording(clips[id]):'';tag.dataset.recording=id;tag.textContent=r.toUpperCase();tag.hidden=!r;}
function escapeHtml(text){return text.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function instructionHtml(text){return '“'+escapeHtml(text).replace(/\*\*(.+?)\*\*/g,'<mark>$1</mark>')+'”';}
function notice(text='Media could not be loaded. Please try again.') {
 $('#notice').textContent=text;$('#notice').hidden=false;clearTimeout(notice.timer);notice.timer=setTimeout(()=>{$('#notice').hidden=true;},5000);
}
function deferLoad(video) {
 let changed=false;
 video.querySelectorAll('source[data-src]').forEach(s=>{s.src=s.dataset.src;delete s.dataset.src;changed=true;});
 if(changed)video.load();
}
function play(video) {
 deferLoad(video);
 return video.play().catch(e=>{if(!['AbortError','NotAllowedError'].includes(e.name))notice();});
}
function setVideo(video,id,start=false) {
 video.pause();video.removeAttribute('src');video.replaceChildren();video.poster=picture(id);
 const source=document.createElement('source');source.type='video/mp4';source.dataset.src=movie(id);video.append(source);video.setAttribute('aria-label',clips[id]?.title||'Constructed action supervision');video.load();if(start)play(video);
}
function pauseAll(except=null){$$('video').forEach(v=>{if(v!==except)v.pause();});}
$$('video').forEach(video=>video.addEventListener('error',()=>{if(video.currentSrc)notice();}));
function formatValue(value){const s=Number(value).toFixed(2);return s.endsWith('00')?s.slice(0,-1):s.endsWith('0')?s.slice(0,-1):s;}

// One large comparison at a time gives every source model a readable permanent label.
let activeBenchmark='libero';let chartRequest=0;let activeView='chart';
// Table alternative to the chart: every model ranked by score, ours shaded, the best score in bold
function benchmarkTable(b){
 const rows=[...b.rows].sort((x,y)=>y.value-x.value);const best=rows[0].value;
 const unit=b.metric.startsWith('Success')?'%':'';const showSize=b.rows.some(r=>r.reported_size_b!==null);
 return `<div class="benchmark-table-wrap"><table class="benchmark-table"><caption>${escapeHtml(b.title)} — ${escapeHtml(b.metric)}${b.setting&&b.setting!=='Presentation aggregate'?`, ${escapeHtml(b.setting)}`:''}. Higher is better.</caption><thead><tr><th scope="col">#</th><th scope="col">Model</th>${showSize?'<th scope="col">Size (B)</th>':''}<th scope="col">${escapeHtml(b.metric)}</th></tr></thead><tbody>${rows.map((r,i)=>`<tr class="${r.ours?'ours':''}"><td>${i+1}</td><td>${escapeHtml(r.model)}</td>${showSize?`<td>${r.reported_size_b??'–'}</td>`:''}<td class="${r.value===best?'best':''}">${formatValue(r.value)}${unit}</td></tr>`).join('')}</tbody></table></div>`;
}
function selectModel(index,svg){
 const b=benchmarkData.benchmarks.find(x=>x.id===activeBenchmark);const row=b.rows[index];if(!row)return;
 if(svg){svg.querySelectorAll('.chosen-model').forEach(e=>e.classList.remove('chosen-model'));svg.querySelectorAll(`#model-${index},#marker-${index}`).forEach(e=>e.classList.add('chosen-model'));}
}
async function renderCharts(id=activeBenchmark){
 if(!benchmarkData)return;activeBenchmark=id;const b=benchmarkData.benchmarks.find(x=>x.id===id);const request=++chartRequest;
 $$('[data-benchmark]').forEach(button=>{const active=button.dataset.benchmark===id;button.classList.toggle('active',active);button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});
 $('#benchmark-grid').setAttribute('aria-labelledby','benchmark-tab-'+id);
 $('#benchmark-grid').innerHTML=`<article class="benchmark-feature"><div class="benchmark-feature-heading"><div><h3>${b.title}</h3>${b.kind==='bar'?'<p>Agent-assisted systems</p>':b.setting==='Presentation aggregate'?'':`<p>${b.setting}</p>`}</div><div class="view-toggle" role="group" aria-label="Show as"><button type="button" data-view="chart" aria-pressed="${activeView==='chart'}">Chart</button><button type="button" data-view="table" aria-pressed="${activeView==='table'}">Table</button></div></div><div class="benchmark-chart-view" ${activeView==='chart'?'':'hidden'}><p class="chart-mobile-hint">Swipe sideways to inspect model labels. Select a name or marker to highlight it.</p><div class="chart-surface" id="chart-surface" aria-label="${b.title}: all ${b.rows.length} source models are named"><img src="assets/figures/${id}-labeled.svg" alt="${b.title} with all ${b.rows.length} source model names" width="1340" height="800"></div></div><div class="benchmark-table-view" ${activeView==='table'?'':'hidden'}>${benchmarkTable(b)}</div></article>`;
 $$('[data-view]').forEach(button=>button.addEventListener('click',()=>{
  activeView=button.dataset.view;
  $$('[data-view]').forEach(x=>x.setAttribute('aria-pressed',String(x===button)));
  $('.benchmark-chart-view').hidden=activeView!=='chart';$('.benchmark-table-view').hidden=activeView!=='table';
 }));
 selectModel(b.rows.findIndex(r=>r.ours));
 try{
  const response=await fetch(`assets/figures/${id}-labeled.svg`);if(!response.ok)throw new Error('figure unavailable');const xml=new DOMParser().parseFromString(await response.text(),'image/svg+xml');if(request!==chartRequest)return;
  const svg=document.importNode(xml.documentElement,true);svg.removeAttribute('width');svg.removeAttribute('height');svg.setAttribute('role','group');svg.setAttribute('aria-label',`${b.title}: ${b.rows.length} named models`);$('#chart-surface').replaceChildren(svg);
  b.rows.forEach((row,index)=>svg.querySelectorAll(`#model-${index},#marker-${index}`).forEach(group=>{
   group.setAttribute('role','button');group.setAttribute('tabindex','0');group.setAttribute('aria-label',`${row.model}: ${formatValue(row.value)} ${b.metric}; reported size ${row.reported_size_b===null?'not supplied':row.reported_size_b+' billion'}`);
   const title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent=group.getAttribute('aria-label');group.prepend(title);
   function highlight(){svg.classList.add('has-highlight');svg.querySelectorAll('.highlight-model').forEach(e=>e.classList.remove('highlight-model'));svg.querySelectorAll(`#model-${index},#marker-${index}`).forEach(e=>e.classList.add('highlight-model'));}
   group.addEventListener('pointerenter',highlight);group.addEventListener('focus',highlight);group.addEventListener('click',()=>selectModel(index,svg));group.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectModel(index,svg);}});group.addEventListener('blur',()=>svg.classList.remove('has-highlight'));
  }));
  // Every model keeps its label, but only ours and the top three are at full strength
  const prominent=new Set([...b.rows.keys()].sort((x,y)=>b.rows[y].value-b.rows[x].value).slice(0,3));prominent.add(b.rows.findIndex(r=>r.ours));
  b.rows.forEach((_,index)=>{if(!prominent.has(index))svg.querySelector(`#model-${index}`)?.classList.add('label-quiet');});
  svg.addEventListener('pointerleave',()=>svg.classList.remove('has-highlight'));selectModel(b.rows.findIndex(r=>r.ours),svg);
  if(innerWidth<700)$('#chart-surface').scrollLeft=($('#chart-surface').scrollWidth-$('#chart-surface').clientWidth)/2;
 }catch(error){if(request===chartRequest)notice('The enlarged figure is available; interactive labels could not be loaded.');}
}
fetch('assets/data/benchmarks.json').then(response=>{if(!response.ok)throw new Error('Chart source unavailable');return response.json();}).then(data=>{
 benchmarkData=data;data.benchmarks.forEach(b=>{const button=document.createElement('button');button.id='benchmark-tab-'+b.id;button.dataset.benchmark=b.id;button.setAttribute('role','tab');button.setAttribute('aria-controls','benchmark-grid');button.innerHTML=`<span>${b.title}</span><strong>${formatValue(b.ours.value)}${b.metric.startsWith('Success')?'<small>%</small>':''}</strong>`;button.addEventListener('click',()=>renderCharts(b.id));$('#benchmark-selector').append(button);});renderCharts();
}).catch(()=>{notice('The benchmark source could not be loaded. Please reload the page.');$('#benchmark-grid').innerHTML='<img class="full-width" src="assets/figures/benchmark-overview-labeled.svg" alt="Benchmark overview">';});

// Muted small-window playback is automatic while a preview is visible.
const previewVisibility=new Map();
function resumeVisiblePreviews(){if(document.hidden||modal.open||reducedMotion.matches)return;previewVisibility.forEach((visible,video)=>{if(visible&&!video.hidden&&video.getClientRects().length)play(video);});}
const previewObserver=new IntersectionObserver(entries=>{entries.forEach(entry=>{previewVisibility.set(entry.target,entry.isIntersecting);if(!entry.isIntersecting||modal.open||document.hidden||reducedMotion.matches)entry.target.pause();else play(entry.target);});},{threshold:.2});
function observePreview(video){video.muted=true;video.loop=true;video.playsInline=true;video.autoplay=!reducedMotion.matches;video.addEventListener('play',()=>{if(modal.open)video.pause();});previewObserver.observe(video);}
$$('.teaser-video').forEach(observePreview);observePreview($('#sequence-video'));observePreview($('#quality-stage-video'));
$$('.generalization-grid video').forEach(observePreview);
$$('[data-teaser-index]').forEach(button=>button.addEventListener('click',()=>{
 const index=Number(button.dataset.teaserIndex);$$('[data-teaser-index]').forEach(b=>{const active=b===button;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
 $$('.teaser-cell').forEach((cell,i)=>{cell.classList.toggle('mobile-active',i===index);const video=cell.querySelector('video');if(i!==index)video.pause();else if(!reducedMotion.matches)play(video);});
}));
const taskIds=['pick-place','spray-bottle','material-loading','laundry','optical-module'];
$('#evaluation-grid').classList.toggle('five-clips',taskIds.length===5);
taskIds.forEach(id=>{
 const clip=clips[id];const button=document.createElement('button');button.className='task-card';button.dataset.video=id;button.setAttribute('aria-label','Expand '+clip.title);
 button.innerHTML=`<div class="task-picture"><video class="inline-preview" poster="${picture(id)}" muted loop playsinline preload="none" aria-label="${clip.title}"><source data-src="${movie(id)}" type="video/mp4"></video><span class="task-category">${clip.category}</span><span class="task-play" aria-hidden="true">↗</span></div><div class="task-caption"><div><h3>${clip.title}</h3>${clip.instruction?`<p class="task-instruction">${instructionHtml(clip.instruction)}</p>`:''}</div></div>`;button.querySelector('.task-picture').append(recordingTag(id));$('#evaluation-grid').append(button);observePreview(button.querySelector('video'));
});
// Labels written into the HTML (teaser, tea stages) follow the clip table above
$$('[data-recording]').forEach(el=>{if(el.classList.contains('speed-tag'))setRecordingTag(el,el.dataset.recording);else el.textContent=recording(clips[el.dataset.recording])||'Speed not labeled';});
// Every other video gets the same on-video tag
$$('.generalization-grid [data-video]').forEach(b=>b.append(recordingTag(b.dataset.video)));
let activeSequence='tea-sequence';
const sequenceTag=recordingTag(activeSequence);$('.long-horizon-screen').append(sequenceTag);
$$('[data-sequence]').forEach(button=>button.addEventListener('click',()=>{
 $$('[data-sequence]').forEach(b=>{const active=b===button;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});activeSequence=button.dataset.sequence;setVideo($('#sequence-video'),activeSequence,true);setRecordingTag(sequenceTag,activeSequence);
}));
$('#sequence-expand').addEventListener('click',()=>openVideo(activeSequence,$('#sequence-expand')));

// Three sources stay visible together. The wall is illustrative, not a statistical diversity score.
const sources={
 robot:{title:'Robot trajectories',kicker:'RECORDED INTERACTION',scale:'10K h',scaleNote:'real + simulation',color:'#4977b1',description:'Diverse robot embodiments and workspaces, with directly recorded manipulation behavior.',tags:['Robots & end effectors','Workspaces','Manipulation'],source:'Presentation, slides 7–8',generated:false},
 human:{title:'Human videos',kicker:'EGOCENTRIC ACTIVITY',scale:'10K h',scaleNote:'human data',color:'#8766b1',description:'First-person activities spanning tools, everyday objects, and a wide range of environments.',tags:['Activities & tools','Environments','Hand motion'],source:'Presentation, slides 7–8',generated:false},
 image:{title:'Image-derived targets',kicker:'CONSTRUCTED SUPERVISION',scale:'15M',scaleNote:'source images',color:'#ac7c35',description:'Scene and object coverage illustrated through constructed robot-motion targets over still images.',tags:['Objects & layouts','Viewpoints','Spatial supervision'],source:'Presentation, slides 9–10',generated:true}
};
Object.entries(sources).forEach(([id,data])=>{
 const card=document.createElement('article');card.className='source-summary';card.style.setProperty('--source-color',data.color);
 const title=id==='robot'?'Robot data':id==='human'?'Human data':'Vision–action data';
 card.innerHTML=`<div class="source-summary-title"><h3>${title}</h3><strong>${data.scale}<small>${data.scaleNote}</small></strong></div><p>${data.description}</p>`;$('#diversity-grid').append(card);
});

// Every source shares a full-pipeline overview and numbered processing steps.
const processingPipelines={
 image:{title:'Vision–action supervision',overview:null,steps:[
  {id:'overview',title:'Full pipeline',url:'assets/figures/vision-action-pipeline.svg',kind:'Pipeline overview'},
  {id:'original',title:'Input image',asset:'image-original',kind:'Observation'},
  {id:'geometry',title:'Recover geometry',asset:'image-geometry',kind:'Geometry'},
  {id:'objects',title:'Identify objects',asset:'image-objects',kind:'Annotations'},
  {id:'spatial',title:'Ground the task',asset:'image-spatial',kind:'Spatial grounding'},
  {id:'actions',title:'Construct motion targets',asset:'image-actions',video:'image-actions',kind:'Generated supervision'}]},
 robot:{title:'Robot data processing',overview:'quality-robot-overview',steps:[
  {id:'overview',title:'Full pipeline',asset:'quality-robot-overview',kind:'Pipeline overview'},
  {id:'format',title:'Data format unification',asset:'quality-robot-format'},
  {id:'video',title:'Video data improvement',asset:'quality-robot-video'},
  {id:'calibration',title:'Camera calibration',asset:'quality-robot-calibration'},
  {id:'tcp',title:'Robot & TCP alignment',asset:'quality-robot-tcp'},
  {id:'motion',title:'Motion data repair',asset:'quality-robot-motion'},
  {id:'gripper',title:'Gripper value unification',asset:'quality-robot-gripper'},
  {id:'language',title:'Instruction–video consistency',asset:'quality-robot-language'},
  {id:'invalid',title:'Invalid-data flagging',asset:'quality-robot-invalid'},
  {id:'redundancy',title:'Redundant segment filtering',asset:'quality-robot-redundancy'}]},
 human:{title:'Human video processing',overview:'quality-human-overview',steps:[
  {id:'overview',title:'Full pipeline',asset:'quality-human-overview',kind:'Pipeline overview'},
  {id:'reconstruct',title:'3D reconstruction',asset:'quality-human-reconstruct'},
  {id:'curate',title:'Motion curation',asset:'quality-human-curate'},
  {id:'language',title:'Language grounding',asset:'quality-human-language'},
  {id:'align',title:'Aligned episodes',asset:'quality-human-align'}]}
};
const qualityTag=recordingTag();$('.quality-stage-main').append(qualityTag);
let activeQuality='image',activeQualityStep='overview';
function getQualityStage(){return processingPipelines[activeQuality].steps.find(s=>s.id===activeQualityStep);}
function showQualityStep(id){
 const pipeline=processingPipelines[activeQuality],step=pipeline.steps.find(s=>s.id===id);if(!step)return;activeQualityStep=id;
 $('#pipeline-return').hidden=id==='overview';$('.quality-stage-layout').classList.toggle('wide-pipeline-overview',id==='overview');
 $$('[data-quality-step]').forEach(button=>{const active=button.dataset.qualityStep===id;button.classList.toggle('active',active);button.setAttribute('aria-pressed',String(active));});
 $('.quality-stage-main').classList.toggle('has-video',Boolean(step.video));setRecordingTag(qualityTag,step.video||'');
 const video=$('#quality-stage-video');video.pause();video.hidden=!step.video;$('#quality-stage-picture-button').hidden=Boolean(step.video);$('#quality-video-expand').hidden=!step.video;
 if(step.video){if(!video.getAttribute('src'))video.src=movie(step.video);play(video);}else{$('#quality-stage-picture').src=step.url||picture(step.asset);$('#quality-stage-picture').alt=step.title;}
}
function selectQuality(id){
 activeQuality=id;const pipeline=processingPipelines[id];$$('[data-quality]').forEach(button=>{const active=button.dataset.quality===id;button.classList.toggle('active',active);button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});$('#quality-panel').setAttribute('aria-labelledby','quality-tab-'+id);$('#quality-heading').textContent=pipeline.title;
 const selector=$('#quality-stage-selector');selector.replaceChildren();selector.hidden=false;
 pipeline.steps.forEach((stage,index)=>{const button=document.createElement('button');button.dataset.qualityStep=stage.id;button.innerHTML=`<span>${index===0?'◎':String(index).padStart(2,'0')}</span>${stage.title}`;button.addEventListener('click',()=>showQualityStep(stage.id));selector.append(button);});
 showQualityStep('overview');
}
$$('[data-quality]').forEach(button=>button.addEventListener('click',()=>selectQuality(button.dataset.quality)));
$('#pipeline-return').addEventListener('click',()=>showQualityStep('overview'));
$('#quality-stage-picture-button').addEventListener('click',()=>{const stage=getQualityStage();openPicture(stage.url||picture(stage.asset),stage.title,'',$('#quality-stage-picture-button'),stage.kind||'PROCESSING DETAIL');});
selectQuality('image');

// Native dialog for source figures, plots, samples, and research clips.
function startModal(trigger,title,kicker,caption){
 modalTrigger=trigger;pauseAll();
 $('#media-title').textContent=title;$('#media-kicker').textContent=kicker;
 $('#modal-video').hidden=true;$('#modal-picture').hidden=true;$('#modal-gallery').hidden=true;$('#modal-gallery').replaceChildren();
 $('#modal-meta').hidden=true;$$('.modal-step').forEach(b=>b.hidden=true);modalGroup=[];modalTag.hidden=true;
 document.body.classList.add('dialog-open');if(!modal.open)modal.showModal();
}
// Clips opened from a set (task grid, teaser, tea stages, tea variants) can be stepped through in the viewer
let modalGroup=[],modalIndex=0;
const modalTag=recordingTag();$('.modal-stage').append(modalTag);
function groupFor(id,trigger){
 if(trigger?.closest?.('#evaluation-grid'))return taskIds;
 if(trigger?.closest?.('.teaser-grid'))return $$('.teaser-cell').map(b=>b.dataset.video);
 if(trigger?.closest?.('.generalization-grid'))return $$('.generalization-grid [data-video]').map(b=>b.dataset.video);
 if(trigger?.id==='sequence-expand')return $$('[data-sequence]').map(b=>b.dataset.sequence);
 return [id];
}
function showClip(id){
 const clip=clips[id];if(!clip)return;
 const rec=recording(clip);
 $('#media-title').textContent=clip.title;
 $('#media-kicker').textContent=clip.generated?'GENERATED SUPERVISION':clip.sound?'DEMO VIDEO · WITH SOUND':(rec?rec.toUpperCase():'REAL-ROBOT FOOTAGE');
 const video=$('#modal-video');video.hidden=false;video.muted=!clip.sound;setVideo(video,id,true);setRecordingTag(modalTag,id);
 $('#modal-instruction').innerHTML=clip.instruction?instructionHtml(clip.instruction):'';
 $('#modal-recording').textContent=clip.generated?'Constructed supervision, not a real robot rollout.':'';
 $('#modal-count').textContent=modalGroup.length>1?`${modalIndex+1} / ${modalGroup.length}`:'';
 $('#modal-meta').hidden=!(clip.instruction||clip.generated||modalGroup.length>1);
}
function stepClip(delta){
 if(modalGroup.length<2)return;modalIndex=(modalIndex+delta+modalGroup.length)%modalGroup.length;showClip(modalGroup[modalIndex]);
}
function openVideo(id,trigger){
 if(!clips[id])return;
 startModal(trigger,clips[id].title,'','');
 modalGroup=groupFor(id,trigger);modalIndex=Math.max(0,modalGroup.indexOf(id));
 $$('.modal-step').forEach(b=>b.hidden=modalGroup.length<2);
 showClip(id);
}
$$('.modal-step').forEach(b=>b.addEventListener('click',()=>stepClip(Number(b.dataset.step))));
modal.addEventListener('keydown',event=>{
 if(event.target.closest?.('input,select,textarea'))return;
 if(event.key==='ArrowLeft'){event.preventDefault();stepClip(-1);}
 if(event.key==='ArrowRight'){event.preventDefault();stepClip(1);}
});
function openPicture(src,title,caption,trigger,kicker='SOURCE FIGURE'){
 startModal(trigger,title,kicker,caption);$('#modal-picture').hidden=false;$('#modal-picture').src=src;$('#modal-picture').alt=title;
}
document.addEventListener('click',event=>{
 const videoButton=event.target.closest('[data-video]');if(videoButton){openVideo(videoButton.dataset.video,videoButton);return;}
 const sample=event.target.closest('[data-sample]');if(sample){const source=sources[sample.dataset.source];openPicture(picture(sample.dataset.sample),source.title+' / illustrative sample',`Cropped from ${source.source}. ${source.generated?'Constructed supervision visualization, not a real robot execution.':'Recorded-data illustration from the presentation.'} This is not a randomly selected sample.`,sample,source.generated?'CONSTRUCTED SUPERVISION':'RECORDED DATA EXAMPLE');return;}
 const gallery=event.target.closest('[data-source-gallery]');if(gallery){const id=gallery.dataset.sourceGallery;const source=sources[id];startModal(gallery,source.title+' / sample gallery','ILLUSTRATIVE DATA COVERAGE',`${source.source}. Selected crops from supplied figures, not statistical samples. ${source.generated?'These are constructed action-supervision visualizations.':''}`);$('#modal-gallery').hidden=false;$('#modal-gallery').className='modal-samples';for(let i=1;i<=12;i++){const f=document.createElement('figure');f.innerHTML=`<img src="${picture(`diversity-${id}-${String(i).padStart(2,'0')}`)}" alt="${source.title} example ${i}" width="400" height="300">`;$('#modal-gallery').append(f);}return;}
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
const sectionMap=[['top','#top'],['abstract','#top'],['benchmarks','#benchmarks'],['real-world','#real-world'],['diversity','#diversity'],['method','#method'],['quality','#method'],['model-architecture','#method'],['limitations','#limitations'],['citation','#citation']];
let navFrame=null;
function updateNav(){navFrame=null;let current=null;sectionMap.forEach(([id,hash])=>{if(document.getElementById(id).getBoundingClientRect().top<=Math.min(220,innerHeight*.25))current=hash;});if(innerHeight+scrollY>=document.documentElement.scrollHeight-4)current='#citation';const activeSection=document.querySelector(current||'#top');const band=activeSection?.closest('.section-band,.tinted-section,.introduction-band,.paper-footer');if(band)floatingToc.style.setProperty('--toc-surface',getComputedStyle(band).backgroundColor);nav.querySelectorAll('a').forEach(link=>{const active=link.hash===current;link.classList.toggle('active',active);if(active)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});}
function scheduleNav(){if(navFrame===null)navFrame=requestAnimationFrame(updateNav);}
addEventListener('scroll',scheduleNav,{passive:true});addEventListener('resize',scheduleNav);updateNav();

// The left contents panel becomes a small dismissible drawer on narrow screens.
document.addEventListener('click',event=>{if(innerWidth<1200&&nav.classList.contains('open')&&!floatingToc.contains(event.target)&&!navToggle.contains(event.target))closeNav();});
addEventListener('resize',()=>{if(innerWidth>=1200)closeNav();});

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
