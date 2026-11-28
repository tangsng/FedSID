#!/usr/bin/env python3
"""Restart helper for verify_refs.py: drop stale keys, compute the list of unverified keys, relaunch."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "refs", "verified.json")
v = {r["key"]: r for r in json.load(open(p))}
for k in ["nguyen2022federated", "nguyen2023federated", "nguyen2021federated"]:
    v.pop(k, None)
open(p, "w").write(json.dumps(list(v.values())))
keys = [r["key"] for r in v.values() if r["status"] != "VERIFIED"]
cand = {c["key"] for c in json.load(open(os.path.join(ROOT, "refs", "candidates.json")))["references"]}
keys = [k for k in keys if k in cand]
for k in ["nguyen2021iot", "nguyen2022covid"]:
    if k not in keys:
        keys.append(k)
open("/tmp/s2keys.txt", "w").write(",".join(keys))
print(len(keys), keys)
