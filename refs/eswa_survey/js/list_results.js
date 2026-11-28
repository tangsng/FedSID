(() => {
  const out = [];
  const seen = new Set();
  document.querySelectorAll('a[href*="/science/article/pii"]').forEach(a => {
    const m = a.href.match(/pii\/([A-Z0-9]+)/);
    if (!m || seen.has(m[1])) return;
    const li = a.closest('li') || a.closest('article') || a.parentElement;
    const txt = (li ? li.innerText : a.innerText).replace(/\s+/g, ' ').slice(0, 420);
    seen.add(m[1]);
    out.push(m[1] + ' | ' + a.textContent.trim().slice(0, 200) + ' || ' + txt);
  });
  return out.join('\n');
})()
