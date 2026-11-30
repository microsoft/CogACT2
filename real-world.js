'use strict';

// Share the existing card styles, media viewer and visibility-based playback.
(() => {
 const section = document.getElementById('real-world');
 const diverseGallery = document.getElementById('evaluation-grid');
 const dexterousGallery = document.getElementById('dexterous-grid');
 const generalizationGrid = document.getElementById('generalization-grid');
 let setupPlayback = null;

 function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
 }
 function playbackMetadata(clip) {
  const playback = element('span', 'task-playback');
  if (clip.robot) playback.append(element('span', 'task-robot', clip.robot));
  playback.append(element('span', '', clip.speed));
  return playback;
 }
 function createCard(id, title, compact = false) {
  const clip = clips[id];
  const card = element('button', 'task-card');
  card.type = 'button';
  if (compact) card.classList.add('comparison-card');
  card.dataset.video = id;
  card.setAttribute('aria-label', `Expand ${clip.title}`);
  const frame = element('div', 'task-picture');
  const video = element('video', 'inline-preview');
  video.poster = picture(id);
  video.preload = 'none';
  muteByDefault(video);
  video.loop = true;
  video.playsInline = true;
  video.setAttribute('aria-label', clip.title);
  const source = element('source');
  source.dataset.src = movie(id);
  source.type = 'video/mp4';
  video.append(source);
  video.addEventListener('error', () => { if (video.currentSrc) notice(); });
  frame.append(video);
  const expand = element('span', 'task-play', '↗');
  expand.setAttribute('aria-hidden', 'true');
  const caption = element('div', 'task-caption');
  if (compact) {
   const heading = element('div', 'comparison-caption-heading');
   expand.className = 'comparison-open';
   heading.append(element('h5', '', title || clip.title), expand);
   caption.append(heading);
  } else {
   const heading = element('div', 'scene-caption-heading');
   expand.className = 'scene-open';
   heading.append(element('h3', '', title || clip.title), expand);
   caption.append(heading);
  }
  const metadata = element('div', 'task-metadata');
  metadata.append(playbackMetadata(clip));
  caption.append(metadata);
  card.append(frame, caption);
  return card;
 }
 function observeCards(container) {
  container.querySelectorAll('video').forEach(observePreview);
 }
 function unobserveCard(video) {
  video.pause();
  previewObserver.unobserve(video);
  previewVisibility.delete(video);
 }
 function releaseCards(container) {
  container.querySelectorAll('video').forEach(video => {
   unobserveCard(video);
   video.removeAttribute('src');
   video.replaceChildren();
   video.load();
  });
  container.replaceChildren();
 }
 function selectTab(buttons, selected) {
  buttons.forEach(button => {
   const active = button === selected;
   button.classList.toggle('active', active);
   button.setAttribute('aria-selected', String(active));
   button.tabIndex = active ? 0 : -1;
  });
 }
 // Comparison clips keep their recorded speed and start together after buffering.
 // A finished clip holds its last frame until the whole group restarts.
 function createSetupPlayback(container) {
  const videos = [...container.querySelectorAll('video')];
  let visible = false;
  let destroyed = false;
  let failed = false;
  let needsReset = true;
  let startFrame = null;
  const shouldPlay = () => !destroyed && !failed && visible && videos.every(canPreview);
  function pause() {
   if (startFrame !== null) cancelAnimationFrame(startFrame);
   startFrame = null;
   videos.forEach(video => video.pause());
  }
  function refresh() {
   if (!shouldPlay()) { pause(); return; }
   videos.forEach(deferLoad);
   if (videos.some(video => video.readyState < 3 || video.seeking)) return;
   if (videos.every(video => video.ended)) needsReset = true;
   if (needsReset) {
    needsReset = false;
    videos.forEach(video => { if (video.currentTime > .01 || video.ended) video.currentTime = 0; });
    if (videos.some(video => video.seeking)) return;
   }
   if (startFrame !== null || videos.every(video => !video.paused || video.ended)) return;
   startFrame = requestAnimationFrame(() => {
    startFrame = null;
    if (!shouldPlay() || videos.some(video => video.readyState < 3 || video.seeking)) return;
    videos.filter(video => !video.ended).forEach(video => {
     video.play().catch(error => {
      if (!destroyed && !['AbortError', 'NotAllowedError'].includes(error.name)) notice();
     });
    });
   });
  }
  const onWaiting = () => { pause(); refresh(); };
  const onError = () => { failed = true; pause(); };
  const listeners = [['canplay', refresh], ['seeked', refresh], ['ended', refresh], ['waiting', onWaiting], ['error', onError]];
  videos.forEach(video => {
   video.autoplay = false;
   video.loop = false;
   listeners.forEach(([name, handler]) => video.addEventListener(name, handler));
  });
  const observer = new IntersectionObserver(([entry]) => {
   visible = entry.isIntersecting;
   if (!visible) needsReset = true;
   refresh();
  }, { threshold: .2 });
  observer.observe(container);
  return {
   refresh,
   restart() { pause(); needsReset = true; refresh(); },
   destroy() {
    destroyed = true;
    pause();
    observer.disconnect();
    videos.forEach(video => listeners.forEach(([name, handler]) => video.removeEventListener(name, handler)));
   }
  };
 }
 modal.addEventListener('close', () => setupPlayback?.refresh());
 document.addEventListener('visibilitychange', () => setupPlayback?.refresh());
 reducedMotion.addEventListener('change', () => setupPlayback?.refresh());

 const mobileGallery = matchMedia('(max-width:700px), (pointer:coarse) and (max-width:1000px) and (max-height:550px)');
 const scrollBehavior = () => reducedMotion.matches ? 'instant' : 'smooth';

 function bindSceneCarousel(gallery) {
  const carousel = gallery.closest('.scene-carousel');
  if (!carousel) return () => {}; // An earlier cached page can still use native scrolling.
  const previous = carousel.querySelector('[data-scene-direction="previous"]');
  const next = carousel.querySelector('[data-scene-direction="next"]');
  let cards = [];
  let activeScene = 0;
  let requestedScene = null;
  let galleryWidth = gallery.clientWidth;
  function sceneOffset(index) {
   return Math.min(cards[index].offsetLeft - cards[0].offsetLeft, gallery.scrollWidth - gallery.clientWidth);
  }
  function activateScene(index) {
   activeScene = index;
   cards.forEach((card, i) => card.classList.toggle('is-active', i === index));
  }
  function goToScene(index) {
   requestedScene = Math.max(0, Math.min(cards.length - 1, index));
   activateScene(requestedScene);
   gallery.scrollTo({ left: sceneOffset(requestedScene), behavior: scrollBehavior() });
   syncGallery();
  }
  function arrowOffset() {
   return requestedScene === null ? gallery.scrollLeft : sceneOffset(requestedScene);
  }
  function updateArrows() {
   const offset = arrowOffset();
   previous.hidden = next.hidden = gallery.scrollWidth - gallery.clientWidth <= 2;
   previous.disabled = offset <= 2;
   next.disabled = offset >= gallery.scrollWidth - gallery.clientWidth - 2;
  }
  function moveGallery(direction) {
   const offset = arrowOffset();
   const positions = cards.map((_, index) => sceneOffset(index));
   const target = direction > 0
    ? positions.findIndex(position => position > offset + 2)
    : positions.findLastIndex(position => position < offset - 2);
   if (target !== -1) goToScene(target);
  }
  function syncGallery() {
   // A resize can emit a scroll event before ResizeObserver restores the selection.
   if (gallery.clientWidth !== galleryWidth) return;
   updateArrows();
   if (requestedScene !== null) {
    if (Math.abs(gallery.scrollLeft - sceneOffset(requestedScene)) <= 2) requestedScene = null;
    return;
   }
   const bounds = gallery.getBoundingClientRect();
   const visible = cards.map((card, index) => ({ index, bounds: card.getBoundingClientRect() }))
    .filter(card => Math.min(card.bounds.right, bounds.right) - Math.max(card.bounds.left, bounds.left) >= card.bounds.width * .6);
   if (visible.length && !visible.some(card => card.index === activeScene)) {
    activateScene(visible[0].index);
   }
  }
  previous.addEventListener('click', () => moveGallery(-1));
  next.addEventListener('click', () => moveGallery(1));
  let scrollFrame = null;
  gallery.addEventListener('scroll', () => {
   if (scrollFrame === null) scrollFrame = requestAnimationFrame(() => { scrollFrame = null; syncGallery(); });
  }, { passive: true });
  new ResizeObserver(() => {
   // Keep the selected task visible when the layout changes column count.
   galleryWidth = gallery.clientWidth;
   if (!cards.length) return;
   requestedScene = activeScene;
   gallery.scrollTo({ left: sceneOffset(activeScene), behavior: 'instant' });
   syncGallery();
  }).observe(gallery);
  gallery.addEventListener('focusin', event => {
   const index = cards.indexOf(event.target);
   if (index >= 0) activateScene(index);
  });
  function sceneKeyTarget(key, current) {
   if (key === 'ArrowRight') return Math.min(cards.length - 1, current + 1);
   if (key === 'ArrowLeft') return Math.max(0, current - 1);
   if (key === 'Home') return 0;
   if (key === 'End') return cards.length - 1;
   return null;
  }
  gallery.addEventListener('keydown', event => {
   const current = cards.indexOf(document.activeElement);
   const index = current < 0 ? null : sceneKeyTarget(event.key, current);
   if (index === null) return;
   event.preventDefault();
   cards[index].focus({ preventScroll: true });
   goToScene(index);
  });
  gallery.addEventListener('wheel', () => { requestedScene = null; }, { passive: true });

  // Keep ordinary clicks available for the viewer, but suppress clicks after a drag.
  let drag = null;
  let suppressClickUntil = 0;
  gallery.addEventListener('pointerdown', event => {
   requestedScene = null;
   if (event.pointerType !== 'mouse' || event.button !== 0 || gallery.scrollWidth <= gallery.clientWidth + 2) return;
   drag = { x: event.clientX, left: gallery.scrollLeft, moved: false };
  });
  gallery.addEventListener('pointermove', event => {
   if (!drag || !event.buttons) return;
   const distance = event.clientX - drag.x;
   if (!drag.moved && Math.abs(distance) > 8) {
    drag.moved = true;
    gallery.classList.add('is-dragging');
    gallery.setPointerCapture(event.pointerId);
   }
   if (drag.moved) { event.preventDefault(); gallery.scrollLeft = drag.left - distance; }
  });
  function endDrag() {
   if (drag?.moved) suppressClickUntil = performance.now() + 200;
   drag = null;
   gallery.classList.remove('is-dragging');
  }
  gallery.addEventListener('pointerup', endDrag);
  gallery.addEventListener('pointercancel', endDrag);
  gallery.addEventListener('lostpointercapture', endDrag);
  gallery.addEventListener('dragstart', event => event.preventDefault());
  gallery.addEventListener('click', event => {
   if (performance.now() < suppressClickUntil) { event.preventDefault(); event.stopPropagation(); }
  }, true);
  function reset() {
   cards = [...gallery.children];
   requestedScene = null;
   galleryWidth = gallery.clientWidth;
   activateScene(0);
   gallery.scrollTo({ left: cards.length ? sceneOffset(activeScene) : 0, behavior: 'instant' });
   syncGallery();
  }
  reset();
  return reset;
 }

 whenNearViewport(section, () => fetch('assets/data/realworld.json').then(response => {
  if (!response.ok) throw new Error('Real-world media index unavailable');
  return response.json();
 }).then(data => {
  const sequenceVideo = document.getElementById('sequence-video');
  sequenceVideo.poster = sequenceVideo.dataset.poster;
  Object.assign(clips, data.clips);
  const diverseScenes = [];
  const dexterousScenes = [];
  data.scenes.forEach(id => {
   const group = clips[id].category === 'DEXTEROUS' ? dexterousScenes : diverseScenes;
   group.push(id);
  });
  const actionTabs = [...section.querySelectorAll('[data-generalization-action]')];
  for (const [gallery, ids] of [[diverseGallery, diverseScenes], [dexterousGallery, dexterousScenes]]) {
   gallery.append(...ids.map(id => createCard(id)));
   gallery.setAttribute('aria-busy', 'false');
   bindSceneCarousel(gallery);
   observeCards(gallery);
  }
  const resetComparison = bindSceneCarousel(generalizationGrid);

  const sequenceId = data.views[0];
  const sequenceClip = clips[sequenceId];
  if (sequenceClip.robot) {
   const caption = section.querySelector('.sequence-footer');
   caption.append(element('span', 'task-robot', sequenceClip.robot));
  }
  document.getElementById('sequence-expand').addEventListener('click', event => openVideo(sequenceId, event.currentTarget));

  let generalization = 'setups';
  let action = 'scoop';
  const generalizationTabs = [...section.querySelectorAll('[data-generalization]')];
  const actions = document.getElementById('generalization-actions');
  function setComparisonPlayback() {
   setupPlayback?.destroy();
   setupPlayback = null;
   if (generalization === 'objects' || mobileGallery.matches) {
    observeCards(generalizationGrid);
   } else {
    generalizationGrid.querySelectorAll('video').forEach(unobserveCard);
    setupPlayback = createSetupPlayback(generalizationGrid);
   }
  }
  function renderGeneralization() {
   setupPlayback?.destroy();
   setupPlayback = null;
   releaseCards(generalizationGrid);
   const objects = generalization === 'objects';
   actions.hidden = objects;
   generalizationGrid.setAttribute('role', objects ? 'group' : 'tabpanel');
   if (objects) {
    generalizationGrid.removeAttribute('aria-labelledby');
    generalizationGrid.setAttribute('aria-label', 'Unseen object examples');
   } else {
    generalizationGrid.removeAttribute('aria-label');
    generalizationGrid.setAttribute('aria-labelledby', `generalization-action-${action}`);
   }
   const ids = objects ? data.generalization.objects : data.generalization.setups[action];
   const actionName = actionTabs.find(tab => tab.dataset.generalizationAction === action).querySelector('.action-name').textContent;
   document.getElementById('generalization-current-title').textContent = objects ? 'Unseen objects' : actionName;
   document.getElementById('generalization-count').textContent = `${ids.length} ${objects ? 'objects' : 'settings'}`;
   ids.forEach((id, index) => {
    const title = objects ? clips[id].title : `Setting ${index + 1}`;
    generalizationGrid.append(createCard(id, title, true));
   });
   resetComparison();
   setComparisonPlayback();
  }
  generalizationTabs.forEach(button => button.addEventListener('click', () => {
   if (generalization === button.dataset.generalization) return;
   generalization = button.dataset.generalization;
   selectTab(generalizationTabs, button);
   document.getElementById('generalization-panel').setAttribute('aria-labelledby', button.id);
   renderGeneralization();
  }));
  actionTabs.forEach(button => button.addEventListener('click', () => {
   if (action === button.dataset.generalizationAction) {
    if (setupPlayback) setupPlayback.restart();
    else generalizationGrid.querySelectorAll('video').forEach(video => { if (video.readyState) video.currentTime = 0; });
    return;
   }
   action = button.dataset.generalizationAction;
   selectTab(actionTabs, button);
   renderGeneralization();
  }));
  mobileGallery.addEventListener('change', () => {
   if (generalization === 'setups') setComparisonPlayback();
  });
  renderGeneralization();
  section.querySelectorAll('[data-generalization], [data-generalization-action], #sequence-expand')
   .forEach(button => { button.disabled = false; });
 }).catch(() => {
  [diverseGallery, dexterousGallery].forEach(gallery => {
   gallery.setAttribute('aria-busy', 'false');
   gallery.replaceChildren(element('p', 'realworld-error', 'Real-world videos are unavailable. Please reload the page.'));
  });
 }));
})();
