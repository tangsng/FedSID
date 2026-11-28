(() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const out = {};
  out.title = clean(document.querySelector('h1') && document.querySelector('h1').innerText);
  const doiEl = document.querySelector('a[href*="doi.org"]');
  out.doi = doiEl ? doiEl.getAttribute('href') : '';
  out.headings = [...document.querySelectorAll('#body h2, #body h3, #body h4, article h2, article h3')].map(h => h.tagName + ' | ' + clean(h.innerText));
  out.figures = [...document.querySelectorAll('figure')].map(f => {
    const cap = f.querySelector('figcaption, .caption');
    const img = f.querySelector('img');
    return { caption: clean(cap ? cap.innerText : f.innerText).slice(0, 700), src: img ? (img.src || img.getAttribute('src') || '') : '' };
  });
  out.tables = [...document.querySelectorAll('table')].map(t => {
    const box = t.closest('div');
    const cap = box && box.parentElement && box.parentElement.querySelector('.caption, figcaption');
    return clean(cap ? cap.innerText : '').slice(0, 400);
  });
  const hl = document.querySelector('#highlights, section[id*="highlight"], div[id*="highlight"]');
  out.highlights = hl ? clean(hl.innerText).slice(0, 1500) : '';
  const abs = document.querySelector('#abstracts, section[aria-labelledby*="abstract"], div.abstract');
  out.abstract = abs ? clean(abs.innerText).slice(0, 3000) : '';
  const body = document.querySelector('#body');
  out.body = body ? body.innerText : document.body.innerText;
  return JSON.stringify(out);
})()
