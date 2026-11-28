#!/usr/bin/env python3
"""Print accuracy trajectories and update-geometry diagnostics of finished runs.

Usage: python3 scripts/traj.py <run_id> [<run_id> ...]      (or a glob pattern as first argument)
"""
import glob
import json
import os
import sys

pats = sys.argv[1:]
ids = []
for p in pats:
    ids += [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join("results", p + ".json")))]
marks = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200]
for rid in ids:
    r = json.load(open(os.path.join("results", rid + ".json")))
    h = r["hist"]
    a = h["acc"]
    n = len(a)
    traj = " ".join(f"{t}:{a[t - 1]:.1f}" for t in marks if t <= n)
    print(f"{rid:34s} acc {traj}")
    def at(k, i):
        v = h[k]
        return "  nan " if v[i] is None or v[i] != v[i] else f"{v[i]:.3f}"
    i_mid, i_end = n // 2, n - 1
    mn = [x ** 0.5 if x is not None and x >= 0 else float("nan") for x in h["mean_sq_norm"]]
    print(f"{'':34s} |upd| {mn[9]:.2f}->{mn[i_mid]:.2f}->{mn[i_end]:.2f} "
          f"| coh {at('coherence', 9)}->{at('coherence', i_mid)}->{at('coherence', i_end)} "
          f"| idio {at('idio_ratio_mean', 9)}->{at('idio_ratio_mean', i_end)} "
          f"| cos(g,u) {at('cos_gu', 9)}->{at('cos_gu', i_end)} "
          f"| u-persist {at('u_persist_mean', 9)}->{at('u_persist_mean', i_end)} "
          f"| gamma {at('gamma', 9)}->{at('gamma', i_end)}")
