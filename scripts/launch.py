#!/usr/bin/env python3
"""Parallel experiment launcher.

Reads a run list (JSON lines produced by gen_runs.py) and executes the runs with a bounded
number of concurrent processes per GPU (several small-batch FL jobs share one H100 well).
Finished runs (results/<id>.json exists) are skipped, so the launcher can be re-started.

Usage (detached on the server):
    setsid nohup python3 scripts/launch.py runlists/main.jsonl --per_gpu 5 > logs/_launcher.out 2>&1 < /dev/null &
"""
import argparse
import json
import os
import subprocess
import sys
import time


def gpu_free_mb(gpus):
    """Free memory per GPU (MiB) from nvidia-smi; the box is shared, so scheduling must respect it."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                      timeout=20).decode()
        free = {l.split(",")[0].strip(): int(l.split(",")[1]) for l in out.strip().splitlines()}
        return {g: free.get(g, 0) for g in gpus}
    except Exception:
        return {g: 0 for g in gpus}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runlists", nargs="+")
    ap.add_argument("--per_gpu", type=int, default=4)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--out", default="results")
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min_free_mb", type=int, default=9000, help="do not start a job unless this much GPU memory is free")
    a = ap.parse_args()

    runs = []
    for rl in a.runlists:
        with open(rl) as f:
            runs += [json.loads(l) for l in f if l.strip()]
    # de-duplicate by id, keep order
    seen, uniq = set(), []
    for r in runs:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    todo = [r for r in uniq if not os.path.exists(os.path.join(a.out, r["id"] + ".json"))]
    print(f"[launcher] {len(uniq)} runs in list, {len(uniq) - len(todo)} finished, {len(todo)} to run", flush=True)
    if not todo:
        return

    gpus = a.gpus.split(",")
    load = {g: 0 for g in gpus}
    running, pending = [], list(todo)
    os.makedirs(a.logdir, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    lpath = os.path.join(a.logdir, "_launcher.log")
    t_start = time.time()

    def lp(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + f" [{(time.time() - t_start) / 60:7.1f} min] " + msg
        print(line, flush=True)
        with open(lpath, "a") as f:
            f.write(line + "\n")

    lp(f"start: {len(todo)} runs, per_gpu={a.per_gpu}, gpus={gpus}")
    n_done = 0
    while pending or running:
        still = []
        for p, r, g in running:
            rc = p.poll()
            if rc is None:
                still.append((p, r, g))
            else:
                load[g] -= 1
                n_done += 1
                lp(f"DONE [{n_done}/{len(todo)}] {r['id']} gpu={g} rc={rc}")
        running = still
        free = gpu_free_mb(gpus)
        while pending:
            # among GPUs below the concurrency limit, use the one with the most free memory
            cands = [g for g in gpus if load[g] < a.per_gpu]
            if not cands:
                break
            g = max(cands, key=lambda k: free.get(k, 0))
            if free.get(g, 0) < a.min_free_mb:
                break
            r = pending.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
            cmd = [sys.executable, "src/main.py"] + r["args"] + ["--out", a.out, "--log_dir", a.logdir]
            lf = open(os.path.join(a.logdir, r["id"] + ".log"), "a")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            load[g] += 1
            running.append((p, r, g))
            lp(f"START {r['id']} gpu={g}")
        time.sleep(5)
    lp("ALL DONE")


if __name__ == "__main__":
    main()
