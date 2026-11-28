#!/usr/bin/env python3
"""Verify every candidate reference online and build the BibTeX file.

For each entry of refs/candidates.json:
  1. If a DOI is given, fetch https://api.crossref.org/works/{DOI}.  If it does not resolve to a
     record whose title matches, search CrossRef (query.bibliographic=<title>) and take the best
     title match.
  2. A CrossRef record is accepted when the normalised title (title + subtitle) matches with
     similarity >= 0.92 and the year agrees (exact, or within +-2 years for online-first vs. print).
  3. If CrossRef cannot resolve the item (ICLR / ICML / NeurIPS / MLSys / AISTATS papers carry no
     DOI there), the Semantic Scholar Graph API is queried (paper/arXiv:<id> when an arXiv id is
     given, otherwise title search).  The DOI recorded for such items is the arXiv DOI
     (10.48550/arXiv.<id>) that Semantic Scholar reports.
  4. Anything still unresolved is reported as FAILED and must be replaced by the authors.

Outputs: refs/verified.json, refs/verification_report.md, refs/crossref_raw/*.json (audit trail),
         paper/refs.bib (author-year style for elsarticle-harv).

Usage: python3 scripts/verify_refs.py [--only key1,key2] [--no-s2]
"""
import argparse
import difflib
import json
import os
import re
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ROOT, "refs")
RAW_DIR = os.path.join(REF_DIR, "crossref_raw")
UA = "fl-paper-refcheck/1.0 (mailto:refcheck@example.org)"
SELECT = "DOI,title,subtitle,author,issued,published-print,published-online,container-title,volume,issue,page,type,event,publisher,article-number"


def http_json(url, tries=5, backoff=3.0, ok_404=True):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 404 and ok_404:
                return None
            time.sleep(backoff * (k + 1))
        except Exception as e:
            last = str(e)
            time.sleep(backoff * (k + 1))
    raise RuntimeError(f"request failed ({last}): {url}")


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def cr_year(m):
    for key in ("published-print", "published-online", "issued"):
        dp = (m.get(key) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            return int(dp[0][0])
    return None


def cr_title(m):
    return re.sub(r"\s+", " ", " ".join((m.get("title") or []) + (m.get("subtitle") or []))).strip()


def cr_authors(m):
    out = []
    for a in m.get("author", []) or []:
        fam, giv = a.get("family"), a.get("given")
        if fam:
            out.append(f"{fam}, {giv}" if giv else fam)
        elif a.get("name"):
            out.append(a["name"])
    return out


def crossref_search(title):
    url = "https://api.crossref.org/works?rows=8&select=" + SELECT + "&query.bibliographic=" + urllib.parse.quote(title)
    js = http_json(url)
    return (js or {}).get("message", {}).get("items", [])


def crossref_doi(doi):
    js = http_json("https://api.crossref.org/works/" + urllib.parse.quote(doi))
    return (js or {}).get("message") if js else None


def s2_fetch(c, tries=40):
    """Semantic Scholar lookup with patient exponential back-off (shared unauthenticated quota)."""
    fields = "title,year,venue,authors,externalIds,publicationVenue,journal"
    if c.get("arxiv"):
        url = f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{c['arxiv']}?fields={fields}"
        list_key = None
    else:
        url = ("https://api.semanticscholar.org/graph/v1/paper/search?limit=5&fields=" + fields +
               "&query=" + urllib.parse.quote(c["title"]))
        list_key = "data"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                js = json.loads(r.read().decode("utf-8"))
                time.sleep(3)
                return js.get("data", []) if list_key else [js]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            # unauthenticated Semantic Scholar quota is shared; a short retry cadence clears it within a few tries
            time.sleep(4 if k % 10 != 9 else 45)
        except Exception:
            time.sleep(5)
    raise RuntimeError("semantic scholar rate limit not cleared")


def tex(s):
    """Escape the characters that CrossRef leaves as HTML entities or that are special in BibTeX."""
    s = (s or "").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&#x2013;", "--")
    s = s.replace("®", "").replace("–", "--").replace("—", "---").replace("’", "'")
    s = re.sub(r"(?<!\\)&", r"\\&", s)
    s = re.sub(r"(?<!\\)%", r"\\%", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--no-s2", action="store_true")
    a = ap.parse_args()
    os.makedirs(RAW_DIR, exist_ok=True)
    cands = json.load(open(os.path.join(REF_DIR, "candidates.json")))["references"]
    if a.only:
        keep = set(a.only.split(","))
        cands = [c for c in cands if c["key"] in keep]
    out_path = os.path.join(REF_DIR, "verified.json")
    done = {r["key"]: r for r in json.load(open(out_path))} if os.path.exists(out_path) else {}
    n_ok = n_fail = 0
    for c in cands:
        key, title, year = c["key"], c["title"], int(c["year"])
        rec = {"key": key, "expected_title": title, "expected_year": year, "expected_venue": c.get("venue"),
               "expected_doi": c.get("doi"), "source": None, "status": "FAILED", "checks": {}}
        # ------------------------------------------------------------------ CrossRef
        items = []
        if c.get("doi"):
            m = crossref_doi(c["doi"])
            time.sleep(1.0)
            rec["checks"]["doi_resolves"] = m is not None
            if m and sim(title, cr_title(m)) >= 0.92:
                items = [m]
        if not items:
            items = crossref_search(title)
            time.sleep(1.0)
        best, best_s = None, 0.0
        for m in items:
            s = sim(title, cr_title(m))
            y = cr_year(m)
            tol = 2 if s >= 0.95 else 1
            if s > best_s and (y is None or abs(y - year) <= tol):
                best, best_s = m, s
        if best is not None and best_s >= 0.92:
            y = cr_year(best)
            venue = (best.get("container-title") or [""])[0] or ""
            if best.get("type") in ("proceedings-article", "book-chapter") and len(best.get("container-title") or []) > 1:
                venue = best["container-title"][-1]
            rec.update({
                "source": "crossref", "status": "VERIFIED", "doi": best["DOI"], "title": cr_title(best),
                "authors": cr_authors(best), "year": y, "venue": venue, "volume": best.get("volume"),
                "issue": best.get("issue"), "pages": best.get("page") or best.get("article-number"),
                "type": best.get("type"), "publisher": best.get("publisher"),
                "event": (best.get("event") or {}).get("name") if best.get("event") else None,
            })
            rec["checks"].update({"title_similarity": round(best_s, 3), "year_match": y == year})
            json.dump(best, open(os.path.join(RAW_DIR, key + ".json"), "w"), indent=1)
        elif not a.no_s2:
            # ------------------------------------------------------------ Semantic Scholar
            rec["checks"]["crossref_best_similarity"] = round(best_s, 3)
            try:
                hits = s2_fetch(c)
            except Exception as e:
                rec["checks"]["s2_error"] = str(e)[:120]
                hits = []
            best, best_s = None, 0.0
            for h in hits:
                s = sim(title, h.get("title", ""))
                if s > best_s and (h.get("year") is None or abs(int(h["year"]) - year) <= 1):
                    best, best_s = h, s
            if best is not None and best_s >= 0.92:
                ext = best.get("externalIds") or {}
                doi = ext.get("DOI")
                if not doi and ext.get("ArXiv"):
                    doi = "10.48550/arXiv." + ext["ArXiv"]
                venue = best.get("venue") or ""
                pv = (best.get("publicationVenue") or {}).get("name")
                if not venue and pv:
                    venue = pv
                rec.update({
                    "source": "semantic_scholar", "status": "VERIFIED", "doi": doi, "title": best.get("title"),
                    "authors": [x.get("name") for x in best.get("authors", [])], "year": best.get("year"), "venue": venue,
                    "volume": None, "issue": None, "pages": None, "type": "preprint" if venue.strip().lower() in ("", "arxiv.org", "arxiv") else "proceedings-article",
                    "arxiv": ext.get("ArXiv"), "s2_paper_id": best.get("paperId"),
                })
                rec["checks"].update({"title_similarity": round(best_s, 3), "year_match": int(best["year"]) == year})
                # bibliographic overrides for items whose arXiv year differs from the venue year
                if c.get("bib_year"):
                    rec["bib_year"] = int(c["bib_year"])
                if c.get("bib_venue"):
                    rec["bib_venue"] = c["bib_venue"]
                json.dump(best, open(os.path.join(RAW_DIR, key + "_s2.json"), "w"), indent=1)
        done[key] = rec
        if rec["status"] == "VERIFIED":
            n_ok += 1
        else:
            n_fail += 1
        print(f"[{rec['status']:8s}] {key:28s} {rec.get('doi')}  {rec['checks']}", flush=True)
        json.dump(list(done.values()), open(out_path, "w"), indent=1)

    verified = list(done.values())
    n_ok = sum(r["status"] == "VERIFIED" for r in verified)
    n_fail = len(verified) - n_ok
    # ------------------------------------------------------------------ report
    lines = ["# Reference verification report", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `scripts/verify_refs.py` "
             f"(CrossRef REST API + Semantic Scholar Graph API).", "",
             f"- candidates: {len(verified)}", f"- verified: {n_ok}", f"- failed: {n_fail}", "",
             "| # | key | status | API | DOI | title sim. | year | venue | volume | issue | pages |",
             "|---|-----|--------|-----|-----|-----------|------|-------|--------|-------|-------|"]
    for i, r in enumerate(verified, 1):
        lines.append("| {i} | {k} | {st} | {src} | {doi} | {tm} | {y} | {v} | {vol} | {iss} | {pg} |".format(
            i=i, k=r["key"], st=r["status"], src=r["source"] or "-", doi=r.get("doi") or "-",
            tm=r["checks"].get("title_similarity", r["checks"].get("crossref_best_similarity", "-")),
            y=r.get("year", "-"), v=(r.get("venue") or "-").replace("|", "/"), vol=r.get("volume") or "-",
            iss=r.get("issue") or "-", pg=r.get("pages") or "-"))
    open(os.path.join(REF_DIR, "verification_report.md"), "w").write("\n".join(lines) + "\n")
    # ------------------------------------------------------------------ BibTeX
    cand_by_key = {c["key"]: c for c in json.load(open(os.path.join(REF_DIR, "candidates.json")))["references"]}
    S2_VENUE = {"International Conference on Learning Representations": "International Conference on Learning Representations (ICLR)",
                "International Conference on Machine Learning": "International Conference on Machine Learning (ICML)",
                "Neural Information Processing Systems": "Advances in Neural Information Processing Systems (NeurIPS)",
                "Conference on Machine Learning and Systems": "Conference on Machine Learning and Systems (MLSys)",
                "International Conference on Artificial Intelligence and Statistics":
                    "International Conference on Artificial Intelligence and Statistics (AISTATS)"}
    bib = []
    for r in verified:
        if r["status"] != "VERIFIED":
            continue
        c = cand_by_key.get(r["key"], {})
        kind = "article" if r["type"] == "journal-article" else ("inproceedings" if r["type"] != "preprint" else "misc")
        year = c.get("bib_year", r.get("bib_year", r["year"]))
        f = {"author": " and ".join(tex(x) for x in r["authors"]), "title": "{" + tex(r["title"]) + "}", "year": str(year), "doi": r.get("doi")}
        if kind == "article":
            f["journal"] = tex(r["venue"])
            if r.get("volume"):
                f["volume"] = r["volume"]
            if r.get("issue"):
                f["number"] = r["issue"]
            if r.get("pages"):
                pg = r["pages"].replace("--", "-")
                f["pages"] = pg.replace("-", "--") if "-" in pg else pg
        elif kind == "inproceedings":
            f["booktitle"] = c.get("bib_venue") or r.get("bib_venue") or r.get("event") or S2_VENUE.get(r["venue"], r["venue"])
            if c.get("bib_pages"):
                f["pages"] = c["bib_pages"].replace("-", "--")
            elif r.get("pages"):
                f["pages"] = r["pages"]
            if r.get("publisher"):
                f["publisher"] = r["publisher"]
        else:
            f["howpublished"] = "arXiv preprint arXiv:" + (r.get("arxiv") or "")
        bib.append("@%s{%s,\n%s\n}" % (kind, r["key"], ",\n".join(f"  {k} = {{{v}}}" for k, v in f.items())))
    os.makedirs(os.path.join(ROOT, "paper"), exist_ok=True)
    open(os.path.join(ROOT, "paper", "refs.bib"), "w").write("\n\n".join(bib) + "\n")
    print(f"verified {n_ok} / {len(verified)} (failed {n_fail}) -> refs/verified.json, paper/refs.bib")


if __name__ == "__main__":
    main()
