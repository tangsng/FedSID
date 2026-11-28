(() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const imgs = [...document.querySelectorAll('img')].filter(i => (i.src || '').includes('ars.els-cdn.com') || (i.getAttribute('src') || '').includes('ars.els-cdn.com'));
  const out = imgs.map(i => ({ src: i.src || i.getAttribute('src'), alt: clean(i.alt), w: i.naturalWidth, h: i.naturalHeight,
    cap: clean((i.closest('figure') || i.parentElement || {}).innerText || '').slice(0, 300) }));
  const caps = [...document.querySelectorAll('[class*="caption"]')].map(e => clean(e.innerText)).filter(t => /^(Fig\.|Table)\s*\d/.test(t));
  return JSON.stringify({ imgs: out, caps: caps });
})()
