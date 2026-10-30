'use strict';
// Art-directed image collections; these positions are not a measured embedding.
(() => {
 const viewport=document.getElementById('space-viewport');const world=document.getElementById('space-world');const dialog=document.getElementById('media-dialog');
 const groups=[{id:'robot',title:'Robot data',x:-245,y:140,z:20,color:'#69a8f4'},{id:'human',title:'Human data',x:245,y:140,z:20,color:'#c69af3'},{id:'image',title:'Vision–action data',x:0,y:-125,z:-90,color:'#edbe72'}];
 const state={yaw:0,pitch:-8,zoom:1,auto:!reducedMotion.matches,interacted:false,hovered:null,visible:false};let frame=null,lastTime=0,drag=null,suppressClick=false;const cards=[],labels=[];
 function canAnimate(){return state.auto&&!state.interacted&&!state.hovered&&!drag&&state.visible&&!document.hidden&&!dialog.open&&!reducedMotion.matches;}
 function stopAnimation(){if(frame!==null)cancelAnimationFrame(frame);frame=null;lastTime=0;world.dataset.rotating='false';}
 function animate(time){frame=null;if(!canAnimate()){stopAnimation();return;}const delta=lastTime?Math.min(time-lastTime,50):16;lastTime=time;state.yaw=(state.yaw+delta*.0035)%360;render();world.dataset.rotating='true';frame=requestAnimationFrame(animate);}
 function updateAnimation(){stopAnimation();if(canAnimate())frame=requestAnimationFrame(animate);}
 function stopForInteraction(){state.interacted=true;updateAnimation();}
 groups.forEach(group=>{
  const cluster=document.createElement('div');cluster.className='sample-cluster';cluster.dataset.cluster=group.id;cluster.style.setProperty('--cluster-color',group.color);cluster.style.transform=`translate3d(${group.x}px,${group.y}px,${group.z}px)`;
  const ring=document.createElement('div');ring.className='cluster-orbit';ring.setAttribute('aria-hidden','true');cluster.append(ring);
  const label=document.createElement('div');label.className='cluster-label';label.innerHTML=`<strong>${group.title}</strong>`;cluster.append(label);labels.push(label);
  for(let i=0;i<12;i++){
   const angle=i*2.39996323,radial=85+(i%3)*15,x=Math.cos(angle)*radial,y=((i%4)-1.5)*39,z=Math.sin(angle)*86;
   const key=`diversity-${group.id}-${String(i+1).padStart(2,'0')}`;const button=document.createElement('button');button.className='space-sample';button.dataset.sample=key;button.dataset.source=group.id;button.dataset.x=x;button.dataset.y=y;button.dataset.z=z;button.setAttribute('aria-label',`${group.title}, illustration ${i+1}. Open image.`);button.innerHTML=`<img src="${picture(key)}" alt="${group.title} example ${i+1}" width="400" height="300" loading="lazy"><span>${String(i+1).padStart(2,'0')}</span>`;
   button.addEventListener('pointerenter',event=>{if(event.pointerType!=='touch'){state.hovered=button;updateAnimation();}});
   button.addEventListener('pointerleave',()=>{if(state.hovered===button){state.hovered=null;updateAnimation();}});
   button.addEventListener('focus',()=>{state.hovered=button;updateAnimation();});button.addEventListener('blur',()=>{if(state.hovered===button){state.hovered=null;updateAnimation();}});
   button.addEventListener('click',stopForInteraction);cluster.append(button);cards.push(button);
  }
  world.append(cluster);
 });
 function baseScale(){return viewport.clientWidth<600?viewport.clientWidth/1250:viewport.clientWidth<900?.74:.96;}
 function render(){
  const scale=baseScale()*state.zoom;world.style.top='47%';world.style.transform=`scale(${scale}) rotateX(${state.pitch}deg) rotateY(${state.yaw}deg)`;
  world.dataset.yaw=state.yaw.toFixed(2);world.dataset.pitch=state.pitch.toFixed(2);world.dataset.zoom=state.zoom.toFixed(2);world.dataset.focus='all';
  cards.forEach(card=>{card.style.transform=`translate3d(${card.dataset.x}px,${card.dataset.y}px,${card.dataset.z}px) rotateY(${-state.yaw}deg) rotateX(${-state.pitch}deg)`;});
  labels.forEach(label=>{label.style.setProperty('--label-size',viewport.clientWidth<600?`${14/scale}px`:'23px');label.style.transform=`translate3d(0,${viewport.clientWidth<600?-225:-135}px,0) rotateY(${-state.yaw}deg) rotateX(${-state.pitch}deg)`;});
 }
 viewport.addEventListener('pointerdown',event=>{if(event.button!==0)return;drag={id:event.pointerId,x:event.clientX,y:event.clientY,yaw:state.yaw,pitch:state.pitch,moved:false,touch:event.pointerType==='touch'};if(drag.touch)state.interacted=true;updateAnimation();});
 viewport.addEventListener('pointermove',event=>{
  if(!drag||drag.id!==event.pointerId)return;const dx=event.clientX-drag.x,dy=event.clientY-drag.y;
  if(!drag.moved&&Math.hypot(dx,dy)>6){if(drag.touch&&Math.abs(dy)>Math.abs(dx)*1.3){drag=null;updateAnimation();return;}drag.moved=true;suppressClick=true;viewport.setPointerCapture(event.pointerId);viewport.classList.add('is-dragging');}
  if(drag.moved){state.yaw=drag.yaw+dx*.22;state.pitch=Math.max(-27,Math.min(23,drag.pitch-(drag.touch?0:dy*.17)));render();}
 });
 function finish(event){
  if(drag?.id!==event.pointerId)return;const moved=drag.moved;drag=null;
  if(viewport.hasPointerCapture(event.pointerId))viewport.releasePointerCapture(event.pointerId);
  if(moved)state.interacted=false;
  const underPointer=event.pointerType==='touch'?null:document.elementFromPoint(event.clientX,event.clientY)?.closest('.space-sample');
  state.hovered=underPointer&&viewport.contains(underPointer)?underPointer:null;
  viewport.classList.remove('is-dragging');setTimeout(()=>suppressClick=false,0);updateAnimation();
 }
 // A drag only pauses automatic rotation; leaving resumes from the current view.
 viewport.addEventListener('pointerleave',()=>{state.hovered=null;updateAnimation();});
 window.addEventListener('pointerup',finish);window.addEventListener('pointercancel',finish);viewport.addEventListener('lostpointercapture',finish);viewport.addEventListener('click',event=>{if(suppressClick){event.preventDefault();event.stopPropagation();}},true);
 viewport.addEventListener('keydown',event=>{
  if(event.target!==viewport)return;const key=event.key;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-','Home'].includes(key))return;event.preventDefault();stopForInteraction();
  if(key==='Home'){state.yaw=0;state.pitch=-8;state.zoom=1;}if(key==='ArrowLeft')state.yaw-=8;if(key==='ArrowRight')state.yaw+=8;if(key==='ArrowUp')state.pitch=Math.min(23,state.pitch+5);if(key==='ArrowDown')state.pitch=Math.max(-27,state.pitch-5);if(key==='+'||key==='=')state.zoom=Math.min(1.7,state.zoom+.15);if(key==='-')state.zoom=Math.max(.65,state.zoom-.15);render();
 });
 if(matchMedia('(hover: none)').matches)viewport.querySelector('.space-instructions').textContent='Tap to pause · Drag to explore · Tap an image';
 new ResizeObserver(render).observe(viewport);new IntersectionObserver(entries=>{state.visible=entries[0].isIntersecting;updateAnimation();},{threshold:.08}).observe(viewport);document.addEventListener('visibilitychange',updateAnimation);dialog.addEventListener('close',updateAnimation);new MutationObserver(updateAnimation).observe(dialog,{attributes:true,attributeFilter:['open']});reducedMotion.addEventListener('change',()=>{state.auto=!reducedMotion.matches;updateAnimation();});render();updateAnimation();
})();
