#!/usr/bin/env python3
"""Build the final experiment queue: everything that is neither finished nor currently running.

Usage: python3 scripts/final_queue.py > runlists/final_queue.jsonl
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

running = set()
try:
    for p in subprocess.check_output(["pgrep", "-f", "python3 src/main[.]py"]).decode().split():
        cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode()
        running.add(cmd.split("--tag ")[1].split()[0])
except Exception:
    pass

runs = []
for f in ["runlists/main_base_cnn.jsonl", "runlists/main_ours_cnn.jsonl", "runlists/abl_cnn_s42.jsonl",
          "runlists/scaffold_fixed.jsonl"]:
    for line in open(f):
        r = json.loads(line)
        if "cifar100_dir0.5" in r["id"] or r["id"] in running or os.path.exists("results/%s.json" % r["id"]):
            continue
        runs.append(r)
for line in open("runlists/part_cnn_s42.jsonl"):
    r = json.loads(line)
    if r["id"].endswith(("_feddyn", "_ours")) and ("fr0.05" in r["id"] or "fr0.5" in r["id"]):
        runs.append(r)
for line in open("runlists/samf_cnn_momo.jsonl"):
    r = json.loads(line)
    if "cifar10_dir0.1" in r["id"]:
        runs.append(r)
seen, out = set(), []
for r in runs:
    if r["id"] not in seen:
        seen.add(r["id"])
        out.append(r)
for r in out:
    print(json.dumps(r))
