#!/usr/bin/env python3
"""Find the arXiv identifier of a paper by title (arXiv API), then confirm the record through the
Semantic Scholar Graph API (paper/arXiv:<id>).  Prints one line per paper."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

TITLES = {
    "stich2019local": "Local SGD Converges Fast and Communicates Little",
    "qu2022generalized": "Generalized Federated Learning via Sharpness Aware Minimization",
    "mulay2024federated": "Federated Learning with Adaptive Sharpness Aware Minimization",
    "zhang2022federated": "Federated Learning with Label Distribution Skew via Logits Calibration",
    "li2020convergence": "On the Convergence of FedAvg on Non-IID Data",
}
UA = "fl-paper-refcheck/1.0 (mailto:refcheck@example.org)"
NS = {"a": "http://www.w3.org/2005/Atom"}


def get(url, tries=30):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=40) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(4 if k % 10 != 9 else 45)
        except Exception:
            time.sleep(5)
    return None


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


res = {}
for key, title in TITLES.items():
    q = "https://export.arxiv.org/api/query?max_results=3&search_query=" + urllib.parse.quote('ti:"%s"' % title)
    xml = get(q)
    aid, found = None, None
    if xml:
        root = ET.fromstring(xml)
        for e in root.findall("a:entry", NS):
            t = re.sub(r"\s+", " ", e.find("a:title", NS).text).strip()
            if norm(t)[:40] == norm(title)[:40]:
                aid = re.sub(r"v\d+$", "", e.find("a:id", NS).text.rsplit("/", 1)[-1])
                found = t
                break
    time.sleep(3)
    s2 = None
    if aid:
        raw = get("https://api.semanticscholar.org/graph/v1/paper/arXiv:%s?fields=title,year,venue,externalIds,authors" % aid)
        if raw:
            s2 = json.loads(raw)
    res[key] = {"arxiv": aid, "arxiv_title": found, "s2": s2}
    print(key, "| arXiv:", aid, "|", (found or "")[:70], "| S2:", (s2 or {}).get("title", "")[:70] if s2 else None,
          "| S2 year/venue:", (s2 or {}).get("year"), (s2 or {}).get("venue"), "| DOI:", ((s2 or {}).get("externalIds") or {}).get("DOI"),
          flush=True)
    time.sleep(3)
json.dump(res, open(sys.argv[1], "w"), indent=1)
