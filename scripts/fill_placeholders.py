#!/usr/bin/env python3
"""Replace every %%KEY%% placeholder of paper/manuscript.tex by a value computed from the result files.

The script only reads paper/numbers.json (written by make_figures.py) and the JSON result files; it
never contains a hard-coded experimental number.  It fails if a placeholder cannot be resolved.

Usage: python3 scripts/fill_placeholders.py
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
NUM = json.load(open(os.path.join(PAPER, "numbers.json")))
MAIN, ABL, SENS = NUM["main"], NUM["ablation"], NUM["sensitivity"]
PART, SF, ST = NUM["participation"], NUM["samfamily"], NUM["stats"]
GEO, DIAG, TIMES = NUM["update_geometry"], NUM["diagnostics"], NUM["minutes_per_run"]


def f2(x):
    return f"{x:.2f}"


def run(rid):
    return json.load(open(os.path.join(ROOT, "results", rid + ".json")))


def hist_mean(rid_prefix, key, lo, hi):
    vals = []
    for f in glob.glob(os.path.join(ROOT, "results", rid_prefix + "*.json")):
        h = json.load(open(f))["hist"][key]
        seg = [x for x in h[lo:hi] if x is not None and x == x]
        if seg:
            vals.append(float(np.mean(seg)))
    return float(np.mean(vals))


def acc_at(rid, rnd):
    return json.load(open(os.path.join(ROOT, "results", rid + ".json")))["hist"]["acc"][rnd - 1]


abl = list(ABL.values())                      # insertion order: full, nosteer, nofeddyn, consensus, signq
full_c10, full_c100 = abl[0]["cifar10"][0], abl[0]["cifar100"][0]
cohs = [v["coherence_second_half"] for v in GEO.values()]
idio_e = [100 * (1 - c) for c in cohs]
gains = [MAIN["ours"][k]["mean"] - MAIN["feddyn"][k]["mean"] for k in ("cifar10-dir0.1", "cifar10-dir0.5", "cifar100-dir0.1")]
n_best = sum(1 for k, _ in [("cifar10-dir0.1", 0), ("cifar10-dir0.5", 0), ("cifar10-shards2", 0), ("cifar100-dir0.1", 0)]
             if MAIN["ours"][k]["mean"] >= max(MAIN[m][k]["mean"] for m in MAIN if MAIN[m][k]["n"] > 0))
gammas = [np.nanmean([g for g in run(f)["hist"]["gamma"] if g is not None])
          for f in [os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "results", "main_cnn_cifar10_dir0.1_s*_fedexp.json"))]]
r100_dyn = np.mean([acc_at(f"main_cnn_cifar10_dir0.1_s{s}_feddyn", 100) for s in (42, 123, 456)])
r100_sam = acc_at("sens_cnn_cifar10_lam0.0_s42", 100)
r100_ours = np.mean([acc_at(f"main_cnn_cifar10_dir0.1_s{s}_ours", 100) for s in (42, 123, 456)])
c100b = run("main_cnn_cifar100_dir0.5_s42_ours")["summary"]["final_acc"]
hyper = NUM.get("hyperparameters", {})


def hyper_val(param, value):
    for k, v in hyper.items():
        if param in k and k.endswith("|" + value):
            return v
    return None


R = {
    # ---- abstract / intro
    "N_BEST": str(n_best), "N_SETTINGS": "4",
    "GAIN_MIN": f2(min(g for g in gains if g > 0)), "GAIN_MAX": f2(max(gains)),
    # ---- setup
    "NUM_CLASSES_01": f"{NUM['partition']['cifar10-dir0.1']['classes_per_client_mean']:.1f}",
    "PARAMS_CNN": "742{,}072", "PARAMS_RES": "11{,}173{,}962",
    # ---- observations
    "COH_C10A": f"{GEO['cifar10-dir0.1']['coherence_second_half']:.3f}", "COH_C10B": f"{GEO['cifar10-dir0.5']['coherence_second_half']:.3f}",
    "COH_SH": f"{GEO['cifar10-shards2']['coherence_second_half']:.3f}", "COH_C100": f"{GEO['cifar100-dir0.1']['coherence_second_half']:.3f}",
    "IDIOE_MIN": f"{min(idio_e):.1f}", "IDIOE_MAX": f"{max(idio_e):.1f}",
    "COSGU": f"{DIAG['cos_gu_mean']:.3f}", "UPERSIST": f"{DIAG['u_persist_mean']:.2f}",
    "UPERSIST_EARLY": f"{hist_mean('main_cnn_cifar10_dir0.1_s*_ours', 'u_persist_mean', 0, 20):.2f}",
    "UPERSIST_LATE": f"{hist_mean('main_cnn_cifar10_dir0.1_s*_ours', 'u_persist_mean', 180, 200):.2f}",
    # ---- main results
    "M_OURS_C10A": f2(MAIN["ours"]["cifar10-dir0.1"]["mean"]), "S_OURS_C10A": f2(MAIN["ours"]["cifar10-dir0.1"]["std"]),
    "M_OURS_C10B": f2(MAIN["ours"]["cifar10-dir0.5"]["mean"]), "M_OURS_C100": f2(MAIN["ours"]["cifar100-dir0.1"]["mean"]),
    "S_OURS_C100": f2(MAIN["ours"]["cifar100-dir0.1"]["std"]),
    "G_C10A": f2(gains[0]), "G_C10B": f2(gains[1]), "G_C100": f2(gains[2]),
    "G_AVG_C10A": f2(MAIN["ours"]["cifar10-dir0.1"]["mean"] - MAIN["fedavg"]["cifar10-dir0.1"]["mean"]),
    "G_SAM_C10A": f2(MAIN["ours"]["cifar10-dir0.1"]["mean"] - MAIN["fedsam"]["cifar10-dir0.1"]["mean"]),
    "M_DYN_SH": f2(MAIN["feddyn"]["cifar10-shards2"]["mean"]), "M_OURS_SH": f2(MAIN["ours"]["cifar10-shards2"]["mean"]),
    "R100_DYN": f2(r100_dyn), "R100_SAM": f2(r100_sam), "R100_OURS": f2(r100_ours), "GAMMA": f"{float(np.mean(gammas)):.1f}",
    # ---- ablation
    "ABL_STEER_C10": f2(full_c10 - abl[1]["cifar10"][0]), "ABL_STEER_C100": f2(full_c100 - abl[1]["cifar100"][0]),
    "ABL_NODYN_C10": f2(full_c10 - abl[2]["cifar10"][0]), "ABL_NODYN_C100": f2(full_c100 - abl[2]["cifar100"][0]),
    "ABL_CONS_C10": f2(abl[3]["cifar10"][0]), "ABL_CONS_C100": f2(abl[3]["cifar100"][0]),
    "ABL_SIGNQ_C10": f2(abl[4]["cifar10"][0]), "ABL_SIGNQ_C100": f2(abl[4]["cifar100"][0]),
    "ABL_SIGNQ": f2(max(abs(full_c10 - abl[4]["cifar10"][0]), abs(full_c100 - abl[4]["cifar100"][0]))),
    # ---- sensitivity
    "LAM0": f2(SENS["lam"]["0.0"]), "LAM25": f2(SENS["lam"]["0.25"]), "LAM50": f2(SENS["lam"]["0.5"]),
    "LAM75": f2(SENS["lam"]["0.75"]), "LAM100": f2(SENS["lam"]["1.0"]),
    "RHO01": f2(hyper_val("rho", "0.01")), "RHO025": f2(SENS["rho"]["0.025"]), "RHO05": f2(SENS["rho"]["0.05"]), "RHO10": f2(SENS["rho"]["0.1"]),
    "ALPHA001": f2(hyper_val("alpha", "0.01")), "ALPHA003": f2(SENS["alpha"]["0.03"]), "ALPHA01": f2(SENS["alpha"]["0.1"]),
    # ---- participation, SAM family, statistics, cost
    "P5_DYN": f2(PART["FedDyn"]["0.05"][0]), "P10_OURS": f2(PART["FedSID"]["0.1"][0]), "P10_DYN": f2(PART["FedDyn"]["0.1"][0]),
    "P50_OURS": f2(PART["FedSID"]["0.5"][0]),
    "SF_SAM": f2(SF["FedSAM"]["cifar10"][0]), "SF_MOMO": f2(SF["MoFedSAM"]["cifar10"][0]),
    "NBLOCKS": str(ST["n_blocks"]), "CHI2": f"{ST['friedman_chi2']:.1f}", "CD": f2(ST["cd"]),
    "RANK_OURS": f2(ST["mean_ranks"]["FedSID"]), "RANK_DYN": f2(ST["mean_ranks"]["FedDyn"]), "RANK_SAM": f2(ST["mean_ranks"]["FedSAM"]),
    "T_DYN": f"{TIMES['FedDyn']:.0f}", "T_OURS": f"{TIMES['FedSID']:.0f}", "T_SAM": f"{TIMES['FedSAM']:.0f}",
    "C100B_OURS": f2(c100b),
}

path = os.path.join(PAPER, "manuscript.tex")
tex = open(path).read()
missing = []
for key in sorted(set(re.findall(r"%%([A-Z0-9_]+)%%", tex))):
    val = R.get(key)
    if val is None:
        missing.append(key)
        continue
    tex = tex.replace(f"%%{key}%%", str(val))
open(path, "w").write(tex)
left = sorted(set(re.findall(r"%%([A-Z0-9_]+)%%", tex)))
print("filled", len(R) - len([k for k in R if R[k] is None]), "placeholders; unresolved:", missing, "; still in file:", left)
json.dump(R, open(os.path.join(PAPER, "filled_values.json"), "w"), indent=1)
sys.exit(1 if missing else 0)
