#!/usr/bin/env python3
"""Turn the raw JSON dumps of ScienceDirect article pages (refs/eswa_survey/raw_<PII>.txt) into a
readable survey: per paper -> outline, figure/table captions, highlights, abstract, full body text;
plus an aggregate table (counts of figures / tables / section names).

Usage: python3 scripts/eswa_survey.py        (run on the GPU server; pure text processing)
"""
import glob
import json
import os
import re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUR = os.path.join(ROOT, "refs", "eswa_survey")
OUT = os.path.join(SUR, "papers")
os.makedirs(OUT, exist_ok=True)

rows, lines = [], ["# Survey of Expert Systems with Applications federated-learning research articles",
                  "", "Source: ScienceDirect article pages (full text access via Tianjin University), accessed 2026-11-26.", ""]
for f in sorted(glob.glob(os.path.join(SUR, "raw_*.txt"))):
    pii = os.path.basename(f)[4:-4]
    raw = open(f, encoding="utf-8").read().strip()
    try:
        d = json.loads(raw)
    except Exception as e:
        lines.append(f"## {pii}: could not parse ({e})")
        continue
    heads = [h for h in d.get("headings", []) if re.match(r"H[234] \| \d", h)]
    figs = [x["caption"] for x in d.get("figures", [])]
    tabs = [t for t in d.get("tables", []) if t]
    # figure captions / image URLs come from the second pass (js/list_figs.js -> figs_<PII>.txt)
    ff = os.path.join(SUR, f"figs_{pii}.txt")
    img_urls = []
    if os.path.exists(ff):
        try:
            g = json.loads(open(ff, encoding="utf-8").read().strip())
            caps = [c for c in g.get("caps", [])]
            alts = sorted({(i.get("alt") or "").strip() for i in g.get("imgs", []) if re.match(r"Fig\.?\s*\d+\.", i.get("alt") or "")})
            figs = figs + caps + alts
            img_urls = sorted({i["src"] for i in g.get("imgs", []) if re.search(r"-gr\d+\.jpg$", i.get("src") or "")})
        except Exception:
            pass
    open(os.path.join(SUR, f"imgurls_{pii}.txt"), "w").write("\n".join(img_urls) + "\n")
    body = d.get("body", "")
    open(os.path.join(OUT, f"{pii}.txt"), "w", encoding="utf-8").write(
        f"{d.get('title','')}\n{d.get('doi','')}\n\nABSTRACT\n{d.get('abstract','')}\n\nHIGHLIGHTS\n{d.get('highlights','')}\n\n"
        + "\n".join(heads) + "\n\n" + body)
    nfig = len({re.match(r"Fig\.?\s*(\d+)", c).group(1) for c in figs if re.match(r"Fig\.?\s*\d", c)})
    ntab = len({re.match(r"Table\s*(\d+)", c).group(1) for c in tabs if re.match(r"Table\s*\d", c)})
    if ntab == 0:   # table captions are also present as text lines in the body
        tabs = sorted(set(m.group(0) for m in re.finditer(r"Table\s*\d+\.\n[^\n]{0,300}", body)))
        tabs = [t.replace("\n", " ") for t in tabs]
        ntab = len(tabs)
    rows.append((pii, d.get("title", "")[:60], d.get("doi", ""), nfig, ntab, len(body.split()), " / ".join(h.split(" | ")[1] for h in heads if h.startswith("H2"))))
    lines += [f"## {d.get('title','')}", "", f"- DOI: {d.get('doi','')}", f"- PII: {pii}", f"- Figures: {nfig}, Tables: {ntab}, body words: ~{len(body.split())}",
              "", "### Outline", ""] + [f"- {h}" for h in heads] + ["", "### Highlights", "", d.get("highlights", ""), "", "### Abstract", "", d.get("abstract", ""),
              "", "### Figure captions", ""] + [f"- {c}" for c in figs if re.match(r"Fig", c)] + ["", "### Table captions", ""] + [f"- {c}" for c in tabs if re.match(r"Table", c)] + [""]

lines += ["## Aggregate", "", "| PII | Title | DOI | Figs | Tables | Words | H2 sections |", "|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append("| " + " | ".join(str(x) for x in r) + " |")
sec = Counter()
for r in rows:
    for s in r[6].split(" / "):
        sec[re.sub(r"^\d+\.?\s*", "", s).strip().lower()] += 1
lines += ["", "Section names (count over papers): " + "; ".join(f"{k} ({v})" for k, v in sec.most_common())]
open(os.path.join(SUR, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[-12:]))
print("papers:", len(rows))
