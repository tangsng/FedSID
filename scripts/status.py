#!/usr/bin/env python3
"""Print a table of finished runs (final accuracy = mean test accuracy over the last 10 rounds)."""
import glob
import json
import os
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else "*"
rows = []
for f in sorted(glob.glob(os.path.join("results", pat + ".json"))):
    with open(f) as fh:
        r = json.load(fh)
    s = r["summary"]
    rows.append((r["run_id"], s["final_acc"], s["best_acc"], s["last_acc"], s["rounds_done"],
                 s["total_time_s"] / 60, s.get("mean_coherence", float("nan")), s.get("mean_cos_gu", float("nan"))))
print(f"{'run_id':48s} {'last10':>7s} {'best':>7s} {'last':>7s} {'rnds':>4s} {'min':>6s} {'coh':>6s} {'cosgu':>6s}")
for rid, fa, ba, la, rd, tm, coh, cg in rows:
    print(f"{rid:48s} {fa:7.2f} {ba:7.2f} {la:7.2f} {rd:4d} {tm:6.1f} {coh:6.3f} {cg:6.3f}")
print(f"{len(rows)} runs")
