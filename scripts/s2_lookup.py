#!/usr/bin/env python3
"""One-off Semantic Scholar title lookups (with retries) for references whose arXiv id was wrong."""
import json
import sys
import time
import urllib.parse
import urllib.request

QUERIES = {
    "stich2019local": "Local SGD Converges Fast and Communicates Little",
    "qu2022generalized": "Generalized Federated Learning via Sharpness Aware Minimization",
    "mulay2024federated": "Federated Learning with Adaptive Sharpness Aware Minimization",
    "zhang2022federated": "Federated Learning with Label Distribution Skew via Logits Calibration",
    "li2020convergence": "On the Convergence of FedAvg on Non-IID Data",
}
UA = "fl-paper-refcheck/1.0 (mailto:refcheck@example.org)"
out = {}
for key, title in QUERIES.items():
    url = ("https://api.semanticscholar.org/graph/v1/paper/search?limit=4&fields=title,year,venue,externalIds,authors&query="
           + urllib.parse.quote(title))
    for k in range(40):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=40) as r:
                js = json.loads(r.read().decode())
                break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                js = {"data": []}
                break
            time.sleep(4 if k % 10 != 9 else 45)
        except Exception:
            time.sleep(5)
    hits = js.get("data", [])
    out[key] = hits
    print(key)
    for h in hits:
        print("   ", h.get("year"), "|", h.get("title")[:95], "|", h.get("venue"), "|", (h.get("externalIds") or {}).get("ArXiv"),
              "|", (h.get("externalIds") or {}).get("DOI"))
    time.sleep(3)
json.dump(out, open(sys.argv[1], "w"), indent=1)
