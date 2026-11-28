#!/usr/bin/env python3
"""Generate run lists (JSON lines: {"id": ..., "args": [...]}) for the experiment phases.

Phases
  pilot : design / hyper-parameter pilots (CIFAR-10, Dir(0.1), seed 42)
  main  : main comparison tables (all methods x datasets x heterogeneity x seeds)
  abl   : ablation study of the proposed method
  sens  : sensitivity to rho, lam and alpha
  part  : robustness to the client participation rate
  samf  : additional SAM-family baselines (FedASAM, MoFedSAM)

Usage: python3 scripts/gen_runs.py <phase> [--model cnn|resnet18gn] [--rounds N] [--seeds 42,123,456]
                                   > runlists/<phase>_<model>.jsonl
"""
import argparse
import json

METHOD_DEFAULTS = {
    "fedavg": [],
    "fedprox": ["--mu", "0.1"],
    "scaffold": [],
    "feddyn": ["--alpha", "0.03", "--wd", "1e-3", "--lr", "0.05"],
    "fedexp": ["--lr", "0.05"],
    "fedsam": ["--rho", "0.05"],
    "fedasam": ["--rho", "0.5"],
    "mofedsam": ["--rho", "0.05"],
    "ours": ["--alpha", "0.03", "--wd", "1e-3", "--lr", "0.05", "--rho", "0.05", "--lam", "0.5"],
}
MAIN_METHODS = ["fedavg", "fedprox", "scaffold", "feddyn", "fedexp", "fedsam", "ours"]


def margs(method, **kw):
    """Method-specific hyper-parameters; keyword overrides replace the defaults."""
    base = list(METHOD_DEFAULTS[method])
    for k, v in kw.items():
        flag = "--" + k
        if flag in base:
            base[base.index(flag) + 1] = str(v)
        else:
            base += [flag, str(v)]
    return ["--method", method] + base


def run(rid, method, dataset="cifar10", partition="dir", alpha_dir=0.1, seed=42, rounds=100, model="cnn", frac=0.1, **kw):
    seed = kw.pop("seed", seed)
    args = (margs(method, **kw) + ["--dataset", dataset, "--partition", partition, "--alpha_dir", str(alpha_dir),
                                   "--seed", str(seed), "--rounds", str(rounds), "--model", model,
                                   "--n_clients", "100", "--frac", str(frac), "--E", "5", "--B", "50",
                                   "--data_root", "data", "--tag", rid])
    if partition == "shards":
        args += ["--shards", "2"]
    return {"id": rid, "args": args}


# ----------------------------------------------------------------------------- phases
def phase_pilot(a):
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []
    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"p{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))
    # ---- baselines (paper-recommended setting + local step-size sweep for the plain ones) ----
    add("fedavg", "fedavg")
    add("fedavg_lr0.05", "fedavg", lr=0.05)
    add("fedavg_lr0.3", "fedavg", lr=0.3)
    add("fedprox", "fedprox")
    add("fedprox_mu0.1", "fedprox", mu=0.1)
    add("scaffold", "scaffold")
    add("scaffold_lr0.3", "scaffold", lr=0.3)
    add("fedexp", "fedexp")
    add("feddyn", "feddyn")
    add("feddyn_a0.03", "feddyn", alpha=0.03)
    add("feddyn_a0.3", "feddyn", alpha=0.3)
    add("fedsam", "fedsam")
    add("fedsam_r0.025", "fedsam", rho=0.025)
    add("fedsam_r0.1", "fedsam", rho=0.1)
    add("fedasam", "fedasam")
    add("mofedsam", "mofedsam")
    # ---- design pilots for the proposed method ----
    add("dynsam_l0", "ours", lam=0.0)                       # FedDyn + local SAM  (no drift steering)
    add("ours_l0.25", "ours", lam=0.25)
    add("ours_l0.5", "ours", lam=0.5)                       # default
    add("ours_l0.75", "ours", lam=0.75)
    add("ours_l1.0", "ours", lam=1.0)                       # pure idiosyncratic direction
    add("ours_consensus", "ours", sam_dir="consensus", lam=0.5)
    add("ours_l0.5_r0.025", "ours", lam=0.5, rho=0.025)
    add("ours_l0.5_r0.1", "ours", lam=0.5, rho=0.1)
    add("ours_a0.03", "ours", lam=0.5, alpha=0.03)
    add("ours_a0.3", "ours", lam=0.5, alpha=0.3)
    add("ours_kappa5", "ours", rho=0.0, kappa=5.0)
    add("ours_kappa20", "ours", rho=0.0, kappa=20.0)
    add("ours_l0.5_kappa5", "ours", lam=0.5, kappa=5.0)
    add("fedsam_idio", "fedsam", sam_dir="idio", lam=0.5)   # drift-steered SAM without FedDyn
    add("ours_l0.5_s123", "ours", lam=0.5, seed=123)
    add("dynsam_l0_s123", "ours", lam=0.0, seed=123)
    add("fedsam_s123", "fedsam", seed=123)
    return runs


def phase_main(a):
    R, seeds, m = a.rounds, a.seeds, a.model
    methods = [x for x in MAIN_METHODS if a.methods is None or x in a.methods]
    runs = []
    for ds in ["cifar10", "cifar100"]:
        for al in [0.1, 0.5]:
            for s in seeds:
                for meth in methods:
                    runs.append(run(f"main_{m}_{ds}_dir{al}_s{s}_{meth}", meth, ds, "dir", al, s, R, m))
    for s in seeds:                                        # pathological non-IID, CIFAR-10
        for meth in methods:
            runs.append(run(f"main_{m}_cifar10_shards2_s{s}_{meth}", meth, "cifar10", "shards", 0.1, s, R, m))
    return runs


def phase_pilot14(a):
    """Final design pilot at R = 200: steering weight, smoothed direction, anisotropic penalty, second seed."""
    s, m, R = 42, a.model, a.rounds
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"dcn_{rid}", method, "cifar10", "dir", 0.1, seed, R, m, **kw))

    add("dyn_idio_l0.25", "ours", lam=0.25)
    add("dyn_idio_l0.5_ema", "ours", lam=0.5, idio_ema=0.5)
    add("dyn_aniso_k1.0_r0", "ours", kappa=1.0, rho=0.0, sam_dir="idio")
    add("dyn_idio_l0.5_r0.025", "ours", lam=0.5, rho=0.025)
    add("feddyn_s123", "feddyn", seed=123)
    add("dyn_sam_l0_s123", "ours", lam=0.0, seed=123)
    add("dyn_idio_l0.5_s123", "ours", lam=0.5, seed=123)
    add("dyn_idio_l1.0", "ours", lam=1.0)
    return runs


def phase_abl(a):
    R, seeds, m = a.rounds, a.seeds, a.model
    runs = []
    variants = {
        "full": dict(),
        "nosteer": dict(lam=0.0),                                   # w/o drift steering -> local SAM on FedDyn
        "nofeddyn": None,                                           # w/o FedDyn -> drift-steered SAM on FedAvg
        "consensus": dict(sam_dir="consensus"),                     # consensus instead of idiosyncratic direction
        "signq": dict(sign_quant=1),                                # 1-bit quantised drift direction
        "ema": dict(idio_ema=0.5),                                  # smoothed drift direction
    }
    for ds in ["cifar10", "cifar100"]:
        for s in seeds:
            for name, kw in variants.items():
                rid = f"abl_{m}_{ds}_dir0.1_s{s}_{name}"
                if kw is None:
                    runs.append(run(rid, "fedsam", ds, "dir", 0.1, s, R, m, sam_dir="idio", lam=0.5))
                else:
                    runs.append(run(rid, "ours", ds, "dir", 0.1, s, R, m, **kw))
    return runs


def phase_sens(a):
    R, seeds, m = a.rounds, a.seeds, a.model
    runs = []
    for ds in ["cifar10", "cifar100"]:
        for s in seeds:
            for r in [0.01, 0.025, 0.05, 0.1, 0.2]:
                runs.append(run(f"sens_{m}_{ds}_rho{r}_s{s}", "ours", ds, "dir", 0.1, s, R, m, rho=r))
            for l in [0.0, 0.25, 0.5, 0.75, 1.0]:
                runs.append(run(f"sens_{m}_{ds}_lam{l}_s{s}", "ours", ds, "dir", 0.1, s, R, m, lam=l))
            for al in [0.01, 0.03, 0.1, 0.3]:
                runs.append(run(f"sens_{m}_{ds}_alpha{al}_s{s}", "ours", ds, "dir", 0.1, s, R, m, alpha=al))
    return runs


def phase_part(a):
    R, seeds, m = a.rounds, a.seeds, a.model
    runs = []
    for s in seeds:
        for fr in [0.05, 0.2, 0.5]:
            for meth in ["fedavg", "feddyn", "fedsam", "ours"]:
                runs.append(run(f"part_{m}_cifar10_dir0.1_fr{fr}_s{s}_{meth}", meth, "cifar10", "dir", 0.1, s, R, m, frac=fr))
    return runs


def phase_samf(a):
    R, seeds, m = a.rounds, a.seeds, a.model
    runs = []
    for ds in ["cifar10", "cifar100"]:
        for s in seeds:
            for meth in ["fedasam", "mofedsam"]:
                runs.append(run(f"samf_{m}_{ds}_dir0.1_s{s}_{meth}", meth, ds, "dir", 0.1, s, R, m))
    return runs


def phase_resnet(a):
    """Reduced matrix for the deeper backbone (ResNet-18 GN)."""
    R, seeds = a.rounds, a.seeds
    m = "resnet18gn"
    runs = []
    for ds in ["cifar10", "cifar100"]:
        for al in [0.1, 0.5]:
            for s in seeds:
                for meth in MAIN_METHODS:
                    runs.append(run(f"main_{m}_{ds}_dir{al}_s{s}_{meth}", meth, ds, "dir", al, s, R, m))
    return runs


def phase_pilot2(a):
    """Second pilot: stabilised FedDyn, and the drift-steered SAM (ascent-direction convention)
    on top of different base solvers (FedAvg / FedProx / SCAFFOLD / FedDyn)."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"q{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    # ---- FedDyn stabilisation ----
    add("feddyn_lr0.05", "feddyn", lr=0.05)
    add("feddyn_lr0.03", "feddyn", lr=0.03)
    add("feddyn_a1.0", "feddyn", alpha=1.0)
    add("feddyn_lr0.05_a0.3", "feddyn", lr=0.05, alpha=0.3)
    add("feddyn_decay0.99", "feddyn", lr_decay=0.99)
    add("feddyn_lr0.05_decay0.99", "feddyn", lr=0.05, lr_decay=0.99)
    add("fedavg_decay0.99", "fedavg", lr_decay=0.99)
    add("fedsam_decay0.99", "fedsam", lr_decay=0.99)
    # ---- drift-steered SAM on FedAvg ----
    for l in [0.25, 0.5, 0.75, 1.0]:
        add(f"avg_idio_l{l}", "fedsam", sam_dir="idio", lam=l)
    add("avg_idio_l0.5_signq", "fedsam", sam_dir="idio", lam=0.5, sign_quant=1)
    add("avg_idio_l0.5_decay0.99", "fedsam", sam_dir="idio", lam=0.5, lr_decay=0.99)
    # ---- on other bases ----
    add("dyn_idio_l0.5_lr0.05", "ours", lam=0.5, lr=0.05)
    add("dyn_idio_l0.5_lr0.1", "ours", lam=0.5)
    add("sc_idio_l0.5", "scaffold", rho=0.05, sam_dir="idio", lam=0.5)
    add("prox_idio_l0.5", "fedprox", rho=0.05, sam_dir="idio", lam=0.5)
    add("sc_sam", "scaffold", rho=0.05)
    return runs


def phase_pilot3(a):
    """Third pilot: anisotropic suppression of the idiosyncratic drift direction (no SAM), FedAvg base."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"r{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    for kap in [0.1, 0.3, 1.0, 3.0]:
        add(f"avg_aniso_k{kap}", "fedavg", sam_dir="idio", kappa=kap)
    add("sam_aniso_k1.0", "fedsam", sam_dir="idio", kappa=1.0)
    add("sc_aniso_k1.0", "scaffold", sam_dir="idio", kappa=1.0)
    add("avg_aniso_k1.0_signq", "fedavg", sam_dir="idio", kappa=1.0, sign_quant=1)
    add("avg_aniso_k1.0_ema", "fedavg", sam_dir="idio", kappa=1.0, idio_ema=0.5)
    add("sam_idio_l0.5_k1.0", "fedsam", sam_dir="idio", lam=0.5, kappa=1.0)
    return runs


def phase_pilot4(a):
    """Fourth pilot: EMA consensus reference for the drift direction, server momentum, lr decay."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"t{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("avgm0.5", "fedavg", server_mom=0.5)
    add("avgm0.8", "fedavg", server_mom=0.8)
    add("avgm0.8_decay0.99", "fedavg", server_mom=0.8, lr_decay=0.99)
    add("avg_idio_l0.5_ce", "fedsam", sam_dir="idio", lam=0.5, cons_ema=0.9)
    add("avg_aniso_k1.0_ce", "fedavg", sam_dir="idio", kappa=1.0, cons_ema=0.9)
    add("avg_aniso_k0.3_ce", "fedavg", sam_dir="idio", kappa=0.3, cons_ema=0.9)
    add("avgm0.8_aniso_k1.0", "fedavg", server_mom=0.8, sam_dir="idio", kappa=1.0, cons_ema=0.9)
    add("avgm0.8_idio_l0.5", "fedsam", server_mom=0.8, sam_dir="idio", lam=0.5, cons_ema=0.9)
    add("avg_idio_l0.5_ce_decay", "fedsam", sam_dir="idio", lam=0.5, cons_ema=0.9, lr_decay=0.99)
    add("avg_aniso_k1.0_ce_decay", "fedavg", sam_dir="idio", kappa=1.0, cons_ema=0.9, lr_decay=0.99)
    return runs


def phase_pilot5(a):
    """Pilot under the final protocol (E local epochs): all baselines and the drift-steered variants."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"u{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("fedavg", "fedavg")
    add("fedavg_lr0.05", "fedavg", lr=0.05)
    add("fedavgm0.8", "fedavg", server_mom=0.8)
    add("fedprox", "fedprox")
    add("scaffold", "scaffold")
    add("fedexp", "fedexp")
    add("feddyn", "feddyn")
    add("feddyn_lr0.05", "feddyn", lr=0.05)
    add("fedsam", "fedsam")
    add("fedasam", "fedasam")
    add("mofedsam", "mofedsam")
    add("fedavg_decay0.99", "fedavg", lr_decay=0.99)
    add("fedsam_decay0.99", "fedsam", lr_decay=0.99)
    add("avg_idio_l0.5", "fedsam", sam_dir="idio", lam=0.5)
    add("avg_idio_l0.5_ce", "fedsam", sam_dir="idio", lam=0.5, cons_ema=0.9)
    add("avg_aniso_k0.3", "fedavg", sam_dir="idio", kappa=0.3)
    add("avg_aniso_k1.0", "fedavg", sam_dir="idio", kappa=1.0)
    add("avg_aniso_k1.0_ce", "fedavg", sam_dir="idio", kappa=1.0, cons_ema=0.9)
    add("avgm0.8_aniso_k1.0", "fedavg", server_mom=0.8, sam_dir="idio", kappa=1.0, cons_ema=0.9)
    add("avgm0.8_idio_l0.5", "fedsam", server_mom=0.8, sam_dir="idio", lam=0.5, cons_ema=0.9)
    add("dyn_idio_l0.5", "ours", lam=0.5, lr=0.05)
    add("dyn_aniso_k1.0", "ours", kappa=1.0, lr=0.05, sam_dir="idio")
    add("avg_idio_l0.5_decay", "fedsam", sam_dir="idio", lam=0.5, lr_decay=0.99)
    add("avg_aniso_k1.0_decay", "fedavg", sam_dir="idio", kappa=1.0, lr_decay=0.99)
    return runs


def phase_pilot6(a):
    """FedDyn-based variants (stable lr) under the E-epoch protocol."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"v{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("dyn_a0.05", "feddyn", lr=0.05, alpha=0.05)
    add("dyn_a0.03", "feddyn", lr=0.05, alpha=0.03)
    add("dyn_sam_l0", "ours", lam=0.0, lr=0.05)
    add("dyn_sam_l0_r0.025", "ours", lam=0.0, lr=0.05, rho=0.025)
    add("dyn_sam_l0_r0.1", "ours", lam=0.0, lr=0.05, rho=0.1)
    add("dyn_idio_l0.5_r0.025", "ours", lam=0.5, lr=0.05, rho=0.025)
    add("dyn_idio_l0.5_r0.1", "ours", lam=0.5, lr=0.05, rho=0.1)
    add("dyn_idio_l0.25", "ours", lam=0.25, lr=0.05)
    add("dyn_idio_l0.75", "ours", lam=0.75, lr=0.05)
    add("dyn_aniso_k0.5", "ours", kappa=0.5, lr=0.05, sam_dir="idio")
    add("dyn_aniso_k3.0", "ours", kappa=3.0, lr=0.05, sam_dir="idio")
    add("dyn_idio_l0.5_aniso_k1.0", "ours", lam=0.5, kappa=1.0, lr=0.05)
    add("dyn_idio_l0.5_ce", "ours", lam=0.5, lr=0.05, cons_ema=0.9)
    add("feddyn_lr0.05_s123", "feddyn", lr=0.05, seed=123)
    add("dyn_sam_l0_s123", "ours", lam=0.0, lr=0.05, seed=123)
    add("dyn_idio_l0.5_s123", "ours", lam=0.5, lr=0.05, seed=123)
    add("fedavg_s123", "fedavg", seed=123)
    add("fedsam_s123", "fedsam", seed=123)
    return runs


def phase_pilot7(a):
    """Local momentum 0.9 for every method (E-epoch protocol)."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        kw.setdefault("momentum", 0.9)
        runs.append(run(f"w{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("fedavg", "fedavg")
    add("fedprox", "fedprox")
    add("scaffold", "scaffold")
    add("fedexp", "fedexp")
    add("feddyn", "feddyn", alpha=0.03, lr=0.05)
    add("feddyn_a0.1_lr0.05", "feddyn", lr=0.05)
    add("feddyn_a0.1_lr0.1", "feddyn")
    add("fedsam", "fedsam")
    add("fedasam", "fedasam")
    add("dyn_sam_l0", "ours", lam=0.0, alpha=0.03, lr=0.05)
    add("dyn_idio_l0.5", "ours", lam=0.5, alpha=0.03, lr=0.05)
    add("dyn_idio_l0.5_a0.1", "ours", lam=0.5, lr=0.05)
    add("dyn_aniso_k1.0", "ours", kappa=1.0, alpha=0.03, lr=0.05, sam_dir="idio")
    add("avg_idio_l0.5", "fedsam", sam_dir="idio", lam=0.5)
    add("avg_aniso_k1.0", "fedavg", sam_dir="idio", kappa=1.0)
    return runs


def phase_pilot8(a):
    """Local momentum 0.9 with a reduced step size."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        kw.setdefault("momentum", 0.9)
        runs.append(run(f"x{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("fedavg_lr0.02", "fedavg", lr=0.02)
    add("fedavg_lr0.01", "fedavg", lr=0.01)
    add("feddyn_a0.03_lr0.02", "feddyn", alpha=0.03, lr=0.02)
    add("feddyn_a0.1_lr0.02", "feddyn", lr=0.02)
    add("fedsam_lr0.02", "fedsam", lr=0.02)
    add("scaffold_lr0.02", "scaffold", lr=0.02)
    return runs


def phase_pilot9(a):
    """ResNet-18 (GN) pilot: does sharpness-aware local training matter for the deeper backbone?"""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, "resnet18gn"
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"y{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    add("feddyn_a0.03_lr0.05", "feddyn", alpha=0.03, lr=0.05)
    add("fedsam_lr0.05", "fedsam", lr=0.05)
    add("dyn_sam_l0", "ours", lam=0.0, alpha=0.03, lr=0.05)
    add("dyn_idio_l0.5", "ours", lam=0.5, alpha=0.03, lr=0.05)
    add("dyn_aniso_k1.0", "ours", kappa=1.0, alpha=0.03, lr=0.05, sam_dir="idio")
    add("fedprox_lr0.05", "fedprox", lr=0.05)
    return runs


def phase_pilot10(a):
    """Balanced Dirichlet partition (equal client sizes): all baselines and the proposed variants, CNN."""
    R, ds, al, s, m = a.rounds, "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, method, **kw):
        seed = kw.pop("seed", s)
        runs.append(run(f"z{m[:3]}_{rid}", method, ds, "dir", al, seed, R, m, **kw))

    if m == "cnn":
        add("fedavg", "fedavg")
        add("fedavg_lr0.05", "fedavg", lr=0.05)
        add("fedprox", "fedprox")
        add("scaffold", "scaffold")
        add("fedexp", "fedexp")
        add("feddyn", "feddyn", lr=0.05)
        add("feddyn_a0.03_lr0.05", "feddyn", alpha=0.03, lr=0.05)
        add("feddyn_a0.03", "feddyn", alpha=0.03)
        add("fedsam", "fedsam")
        add("fedsam_lr0.05", "fedsam", lr=0.05)
        add("fedasam", "fedasam")
        add("mofedsam", "mofedsam")
        add("dyn_sam_l0", "ours", lam=0.0, alpha=0.03, lr=0.05)
        add("dyn_idio_l0.5", "ours", lam=0.5, alpha=0.03, lr=0.05)
        add("dyn_idio_l0.75", "ours", lam=0.75, alpha=0.03, lr=0.05)
        add("dyn_aniso_k1.0", "ours", kappa=1.0, alpha=0.03, lr=0.05, sam_dir="idio")
        add("dyn_idio_l0.5_aniso_k1.0", "ours", lam=0.5, kappa=1.0, alpha=0.03, lr=0.05)
        add("avg_idio_l0.5", "fedsam", sam_dir="idio", lam=0.5)
        add("avg_aniso_k1.0", "fedavg", sam_dir="idio", kappa=1.0)
        add("dyn_sam_l0_a0.1", "ours", lam=0.0, lr=0.05)
    else:
        add("fedavg", "fedavg")
        add("feddyn_a0.03_lr0.05", "feddyn", alpha=0.03, lr=0.05)
        add("feddyn_a0.03", "feddyn", alpha=0.03)
        add("fedsam", "fedsam")
        add("fedsam_lr0.05", "fedsam", lr=0.05)
        add("dyn_sam_l0", "ours", lam=0.0, alpha=0.03, lr=0.05)
        add("dyn_idio_l0.5", "ours", lam=0.5, alpha=0.03, lr=0.05)
        add("dyn_aniso_k1.0", "ours", kappa=1.0, alpha=0.03, lr=0.05, sam_dir="idio")
    return runs


def phase_pilot11(a):
    """Balanced partition, CNN: longer horizon, lr decay and small rho for the FedDyn-based variants."""
    ds, al, s, m = "cifar10", 0.1, 42, a.model
    runs = []

    def add(rid, R, method, **kw):
        runs.append(run(f"acn_{rid}", method, ds, "dir", al, s, R, m, **kw))

    for rid, method, kw in [("fedavg", "fedavg", {}), ("feddyn", "feddyn", dict(alpha=0.03, lr=0.05)),
                            ("fedsam", "fedsam", dict(lr=0.05)), ("dyn_sam_l0", "ours", dict(lam=0.0, alpha=0.03, lr=0.05)),
                            ("dyn_idio_l0.5", "ours", dict(lam=0.5, alpha=0.03, lr=0.05)),
                            ("dyn_idio_l0.75", "ours", dict(lam=0.75, alpha=0.03, lr=0.05))]:
        add(f"{rid}_R200", 200, method, **kw)
    add("feddyn_decay0.99", 100, "feddyn", alpha=0.03, lr=0.05, lr_decay=0.99)
    add("dyn_sam_l0_decay0.99", 100, "ours", lam=0.0, alpha=0.03, lr=0.05, lr_decay=0.99)
    add("dyn_idio_l0.5_decay0.99", 100, "ours", lam=0.5, alpha=0.03, lr=0.05, lr_decay=0.99)
    add("dyn_sam_l0_r0.01", 100, "ours", lam=0.0, alpha=0.03, lr=0.05, rho=0.01)
    add("dyn_sam_l0_r0.025", 100, "ours", lam=0.0, alpha=0.03, lr=0.05, rho=0.025)
    add("dyn_idio_l0.5_r0.025", 100, "ours", lam=0.5, alpha=0.03, lr=0.05, rho=0.025)
    add("dyn_aniso_k0.3", 100, "ours", kappa=0.3, alpha=0.03, lr=0.05, rho=0.0, sam_dir="idio")
    return runs


def phase_pilot12(a):
    """Sensitivity of the FedDyn regularisation strength to the heterogeneity level (balanced partition, CNN)."""
    s, m = 42, a.model
    runs = []

    def add(rid, R, method, ds, pt, al, **kw):
        runs.append(run(f"bcn_{rid}", method, ds, pt, al, s, R, m, **kw))

    for al in [0.5, 1.0]:
        for a_ in [0.01, 0.03, 0.1]:
            add(f"feddyn_a{a_}_dir{al}", 100, "feddyn", "cifar10", "dir", al, alpha=a_, lr=0.05)
    add("feddyn_a0.01", 100, "feddyn", "cifar10", "dir", 0.1, alpha=0.01, lr=0.05)
    add("feddyn_a0.01_lr0.1", 100, "feddyn", "cifar10", "dir", 0.1, alpha=0.01)
    add("fedavg_dir0.5", 100, "fedavg", "cifar10", "dir", 0.5)
    add("fedavg_dir1.0", 100, "fedavg", "cifar10", "dir", 1.0)
    add("feddyn_a0.03_iid", 100, "feddyn", "cifar10", "iid", 0.1, alpha=0.03, lr=0.05)
    add("feddyn_a0.1_iid", 100, "feddyn", "cifar10", "iid", 0.1, alpha=0.1, lr=0.05)
    return runs


def phase_pilot13(a):
    """More local epochs (E=10) and CIFAR-100: does sharpness-aware local training pay off there?"""
    s, m, R = 42, a.model, a.rounds
    runs = []

    def add(rid, method, ds="cifar10", al=0.1, **kw):
        runs.append(run(f"ccn_{rid}", method, ds, "dir", al, s, R, m, **kw))

    for rid, method, kw in [("fedavg", "fedavg", {}), ("feddyn", "feddyn", dict(alpha=0.03, lr=0.05)),
                            ("fedsam", "fedsam", dict(lr=0.05)), ("dyn_sam_l0", "ours", dict(lam=0.0, alpha=0.03, lr=0.05)),
                            ("dyn_idio_l0.5", "ours", dict(lam=0.5, alpha=0.03, lr=0.05))]:
        add(f"E10_{rid}", method, E=10, **kw)
        add(f"c100_{rid}", method, ds="cifar100", **kw)
    add("E2_feddyn", "feddyn", alpha=0.03, lr=0.05, E=2)
    add("E2_fedavg", "fedavg", E=2)
    return runs


PHASES = {"pilot": phase_pilot, "pilot2": phase_pilot2, "pilot3": phase_pilot3, "pilot4": phase_pilot4,
          "pilot5": phase_pilot5, "pilot6": phase_pilot6, "pilot7": phase_pilot7, "pilot8": phase_pilot8,
          "pilot9": phase_pilot9, "pilot10": phase_pilot10, "pilot11": phase_pilot11, "pilot12": phase_pilot12,
          "pilot13": phase_pilot13, "pilot14": phase_pilot14, "main": phase_main, "abl": phase_abl, "sens": phase_sens, "part": phase_part,
          "samf": phase_samf, "resnet": phase_resnet}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=PHASES.keys())
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--methods", default="", help="comma separated subset of methods (main phase)")
    a = ap.parse_args()
    a.seeds = [int(s) for s in a.seeds.split(",")]
    a.methods = [x for x in a.methods.split(",") if x] or None
    for r in PHASES[a.phase](a):
        print(json.dumps(r))


if __name__ == "__main__":
    main()
