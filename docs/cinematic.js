'use strict';
// Behaviour for the cinematic design (see cinematic.css): the hero background video and section fade-ins.
(() => {
 const reduced = matchMedia('(prefers-reduced-motion: reduce)');
 const hero = document.querySelector('.hero-backdrop');
 const dialog = document.getElementById('media-dialog');

 // The hero plays only while on screen and when no viewer is open. paper.js pauses every video when the
 // viewer opens or the tab is hidden, but resumes only the previews it manages, so resume the hero here.
 if (hero) {
  hero.addEventListener('playing', () => {
   const revealVideo = () => hero.classList.add('is-playing');
   if (hero.requestVideoFrameCallback) hero.requestVideoFrameCallback(revealVideo);
   else revealVideo();
  }, { once: true });
  let visible = false;
  const resume = () => {
   if (visible && !reduced.matches && !document.hidden && !dialog?.open) hero.play().catch(() => {});
   else hero.pause();
  };
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; resume(); }, { threshold: .05 }).observe(hero);
  dialog?.addEventListener('close', resume);
  document.addEventListener('visibilitychange', resume);
  reduced.addEventListener('change', resume);
 }

 // Sections fade up as they enter the viewport; skipped with reduced motion
 if (!reduced.matches) {
  const reveal = new IntersectionObserver(entries => entries.forEach(e => {
   if (e.isIntersecting) { e.target.classList.add('is-in'); reveal.unobserve(e.target); }
  }), { threshold: .12, rootMargin: '0px 0px -40px 0px' });
  document.querySelectorAll('.paper-section > *, .abstract-section').forEach(el => {
   if (el.getBoundingClientRect().top > innerHeight) { el.classList.add('reveal'); reveal.observe(el); }
  });
 }
})();
