#!/usr/bin/env python3
"""Build all figures and LaTeX tables of the paper from the JSON files in results/.

Every number produced here is read from `results/<run_id>.json`, i.e. from runs that were
actually executed on the GPU server; nothing is typed in by hand.

Outputs: paper/fig/*.pdf, paper/tables/*.tex, paper/numbers.json
Usage : python3 scripts/make_figures.py [--model cnn] [--rounds 200]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "fig")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

MAIN = ["fedavg", "fedprox", "scaffold", "feddyn", "feddc", "ghbm", "fedexp", "fedsam", "ours"]
LABEL = {"fedavg": "FedAvg", "fedprox": "FedProx", "scaffold": "SCAFFOLD", "feddyn": "FedDyn", "feddc": "FedDC",
         "ghbm": "GHBM", "fedexp": "FedExP", "fedsam": "FedSAM", "mofedsam": "MoFedSAM", "ours": "FedSID"}
COLOR = {"fedavg": "#7f7f7f", "fedprox": "#bcbd22", "scaffold": "#17becf", "feddyn": "#1f77b4", "feddc": "#e377c2",
         "ghbm": "#2ca02c", "fedexp": "#9467bd", "fedsam": "#ff7f0e", "mofedsam": "#8c564b", "ours": "#d62728"}
SETTINGS = [("cifar10", "dir0.1", "CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.1$"), ("cifar10", "dir0.5", "CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.5$"),
            ("cifar10", "shards2", "CIFAR-10, 2 shards"), ("cifar100", "dir0.1", "CIFAR-100, $\\alpha_{\mathrm{Dir}}=0.1$")]
ALL_SETTINGS = SETTINGS + [("cifar100", "dir0.5", "CIFAR-100, $\\alpha_{\mathrm{Dir}}=0.5$")]
SEEDS = (42, 123, 456)
MAIN_SEEDS = (42, 43, 123, 456, 789)


def load_all():
    rows = []
    for f in glob.glob(os.path.join(RES, "*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if "hist" not in r or "summary" not in r:
            continue
        if r["summary"].get("rounds_done", 0) < r["config"]["rounds"]:
            continue                                   # incomplete (interrupted) runs are never used
        c = r["config"]
        rid = r["run_id"]
        # SCAFFOLD diverges with eta = 0.1 (Appendix B): its stable configuration (eta = 0.03) is the one reported,
        # stored under the run id suffix "_scaffold_lr0.03"; the diverged runs are dropped here.
        if rid.endswith("_scaffold_lr0.03"):
            rid = rid[: -len("_lr0.03")]
        elif rid.endswith("_scaffold") and c["lr"] >= 0.1 and rid.startswith("main_"):
            continue
        rows.append({
            "run_id": rid, "method": c["method"], "model": c["model"], "dataset": c["dataset"],
            "partition": c["partition"] + (str(c["alpha_dir"]) if c["partition"] == "dir" else str(c["shards"])),
            "seed": c["seed"], "rounds": c["rounds"], "rho": c["rho"], "lam": c["lam"], "kappa": c["kappa"],
            "alpha": c["alpha"], "mu": c["mu"], "lr": c["lr"], "sam_dir": c["sam_dir"], "frac": c["frac"],
            "cons_ema": c.get("cons_ema", 0.0), "sign_quant": c.get("sign_quant", 0), "idio_ema": c.get("idio_ema", 0.0),
            "drift_prop": c.get("drift_prop", 0),
            "lr_decay": c["lr_decay"], "server_mom": c.get("server_mom", 0.0), "momentum": c.get("momentum", 0.0),
            "E": c.get("E", 5), "pstats": r.get("partition_stats", {}),
            "final_acc": r["summary"]["final_acc"], "best_acc": r["summary"]["best_acc"], "last_acc": r["summary"]["last_acc"],
            "rounds_done": r["summary"]["rounds_done"], "time_min": r["summary"]["total_time_s"] / 60,
            "acc": r["hist"]["acc"], "coherence": r["hist"]["coherence"], "idio_ratio": r["hist"]["idio_ratio_mean"],
            "idio_sq_frac": r["hist"]["idio_sq_frac"], "cos_gu": r["hist"]["cos_gu"], "u_persist": r["hist"]["u_persist_mean"],
            "cos_align": r["hist"]["cos_align_mean"], "mean_sq_norm": r["hist"]["mean_sq_norm"], "loss": r["hist"]["loss"],
        })
    return pd.DataFrame(rows)


def sel(df, **kw):
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m]


def ms(vals):
    vals = np.asarray(vals, dtype=float)
    return vals.mean(), vals.std(ddof=0)          # final_acc is already expressed in percent


def fmt(mean, std, bold=False, under=False, seeds=None):
    s = f"{mean:.2f}$\\pm${std:.2f}"
    if seeds is not None and seeds == 1:
        s = f"{mean:.2f}"
    if bold:
        s = "\\textbf{" + s + "}"
    elif under:
        s = "\\underline{" + s + "}"
    return s


def curve(r, key="acc", window=5):
    n = min(len(a) for a in r[key])
    arr = np.array([a[:n] for a in r[key]], dtype=float)
    if window > 1:
        arr = pd.DataFrame(arr.T).rolling(window, min_periods=1).mean().values.T
    return arr.mean(0), arr.std(0), n


# ----------------------------------------------------------------------------- main table
def main_table(df, model, methods, fname, rounds):
    lines = ["\\begin{tabular}{l" + "c" * len(SETTINGS) + "}", "\\toprule",
             "Method & " + " & ".join(s[2] for s in SETTINGS) + " \\\\", "\\midrule"]
    table = {}
    for m in methods:
        row = []
        for ds, pt, _ in SETTINGS:
            r = sel(df, model=model, dataset=ds, partition=pt, method=m, rounds=rounds)
            r = r[r.run_id.str.startswith("main_")]
            row.append((*ms(r.final_acc), len(r)) if len(r) else (np.nan, np.nan, 0))
        table[m] = row
    for m in methods:
        cells = []
        for j, (mean, std, n) in enumerate(table[m]):
            if n == 0:
                cells.append("--")
                continue
            col = [table[x][j][0] for x in methods]
            order = sorted(range(len(methods)), key=lambda i: (-col[i] if not np.isnan(col[i]) else 1e9))
            rank = order.index(methods.index(m))
            cells.append(fmt(mean, std, bold=(rank == 0), under=(rank == 1 and n >= 2), seeds=n))
        lines.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, fname), "w").write("\n".join(lines) + "\n")
    return {m: {f"{ds}-{pt}": {"mean": float(v[0]), "std": float(v[1]), "n": int(v[2])}
                for (ds, pt, _), v in zip(SETTINGS, row)} for m, row in table.items()}


# ----------------------------------------------------------------------------- convergence curves
def conv_fig(df, model, methods, fname, settings, rounds, window=5):
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 9.5})
    if len(settings) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9))
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(1, len(settings), figsize=(3.5 * len(settings), 3.0))
        axes = np.atleast_1d(axes)
    for ax, (ds, pt, title) in zip(axes, settings):
        for m in methods:
            r = sel(df, model=model, dataset=ds, partition=pt, method=m, rounds=rounds)
            r = r[r.run_id.str.startswith("main_")]
            if len(r) == 0:
                continue
            mu, sd, n = curve(r, "acc", window)
            x = np.arange(1, n + 1)
            ax.plot(x, mu, label=LABEL[m], color=COLOR[m], lw=1.4, ls="--" if m == "ours" else "-")
            if (r.final_acc < 20).any():            # a diverged seed: show the seeds instead of a huge std band
                for acc in r.acc:
                    ax.plot(np.arange(1, len(acc) + 1), pd.Series(acc).rolling(window, min_periods=1).mean().values,
                            color=COLOR[m], lw=0.7, alpha=0.45)
            else:
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.10, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Communication round")
        ax.set_xlim(0, None)
    for ax in axes[::2] if len(settings) == 4 else axes[:1]:
        ax.set_ylabel("Top-1 test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 7.5})


# ----------------------------------------------------------------------------- generic table helper
def write_table(fname, header, rows, full=True):
    if full:
        # full-width table: span exactly \textwidth by distributing the slack between columns
        lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + header + "}"] + rows + ["\\bottomrule", "\\end{tabular*}"]
    else:
        lines = ["\\begin{tabular}{" + header + "}"] + rows + ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, fname), "w").write("\n".join(lines) + "\n")


def variant_cell(df, pattern, model, ds, pt="dir0.1", rounds=None):
    r = df[df.run_id.str.match(pattern) & (df.model == model) & (df.dataset == ds) & (df.partition == pt)]
    if rounds is not None:
        r = r[r.rounds == rounds]
    return (np.nan, np.nan, 0) if len(r) == 0 else (*ms(r.final_acc), len(r))


# ----------------------------------------------------------------------------- motivation / diagnostics
def motivation_fig(df, model, rounds, out):
    plt.rcParams.update({"font.size": 9.5, "legend.fontsize": 7.5})
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.0))
    specs = [("cifar10", "dir0.1", "CIFAR-10 $\\alpha_{\mathrm{Dir}}=0.1$", "#d62728"), ("cifar10", "dir0.5", "CIFAR-10 $\\alpha_{\mathrm{Dir}}=0.5$", "#ff7f0e"),
             ("cifar10", "shards2", "CIFAR-10 2 shards", "#1f77b4"), ("cifar100", "dir0.1", "CIFAR-100 $\\alpha_{\mathrm{Dir}}=0.1$", "#9467bd"),
             ("cifar100", "dir0.5", "CIFAR-100 $\\alpha_{\mathrm{Dir}}=0.5$", "#2ca02c")]
    for ax, key, ylab, title in [(axes[0], "coherence", "coherence $\\kappa_t$", "(a) consensus energy of client updates"),
                                 (axes[1], "idio_ratio", "idiosyncratic ratio\n$\\|d_k\\|\\,/\\,\\|\\Delta_k\\|$", "(b) share of idiosyncratic drift")]:
        for ds, pt, lab, c in specs:
            r = sel(df, model=model, dataset=ds, partition=pt, method="fedavg", rounds=rounds)
            r = r[r.run_id.str.startswith("main_")]
            if len(r) == 0:
                continue
            mu, sd, n = curve(r, key, window=11)
            ax.plot(np.arange(1, n + 1), mu, label=lab, color=c, lw=1.3)
        ax.set_xlabel("Communication round")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].set_ylim(0.80, 1.0)
    ax = axes[2]
    r = sel(df, model=model, dataset="cifar10", partition="dir0.1", method="ours", rounds=rounds)
    r = r[r.run_id.str.startswith("main_")]
    cg, up = None, None
    if len(r):
        cg = curve(r, "cos_gu", window=11)
        up = curve(r, "u_persist", window=11)
        x = np.arange(1, cg[2] + 1)
        ax.plot(x, cg[0], label="$\\cos(\\hat g_k, u_k)$", color="#d62728")
        ax.plot(x, up[0], label="$\\cos(u_k^{(t)}, u_k^{(t-\\ell)})$", color="#2ca02c")
        ax.legend(frameon=False, loc="upper left", fontsize=7, handlelength=1.6, labelspacing=0.4)
    ax.set_xlabel("Communication round")
    ax.set_ylabel("cosine similarity")
    ax.set_title("(c) drift-direction diagnostics\n(\\ours{}, CIFAR-10 $\\alpha_{\mathrm{Dir}}=0.1$)".replace("\\ours{}", "FedSID"))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, out), bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 7.5})
    return {"cos_gu_mean": (float(np.nanmean(cg[0])) if cg else None), "u_persist_mean": (float(np.nanmean(up[0])) if up else None)}


def sensitivity_fig(df, model, rounds, out):
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.0))
    plt.rcParams.update({"font.size": 9.5})
    specs = [("rho", [0.01, 0.025, 0.05, 0.1], r"neighbourhood size $\rho$", "log"),
             ("lam", [0.0, 0.25, 0.5, 0.75, 1.0], r"steering weight $\lambda$", "linear"),
             ("alpha", [0.01, 0.03, 0.1], r"regularisation strength $\alpha$", "log")]
    out_d = {}
    explicit = {("rho", 0.01): "sens_cnn_cifar10_rho0.01_s42", ("rho", 0.025): "dcn_dyn_idio_l0.5_r0.025", ("rho", 0.1): "sens_cnn_cifar10_rho0.1_s42",
                ("rho", 0.05): "main_cnn_cifar10_dir0.1_s42_ours", ("alpha", 0.03): "main_cnn_cifar10_dir0.1_s42_ours",
                ("alpha", 0.01): "sens_cnn_cifar10_alpha0.01_s42", ("alpha", 0.1): "sens_cnn_cifar10_alpha0.1_s42",
                ("lam", 0.5): "main_cnn_cifar10_dir0.1_s42_ours"}
    for ax, (key, values, xlabel, xs) in zip(axes, specs):
        ys, es = [], []
        for v in values:
            rid = explicit.get((key, v), f"sens_cnn_cifar10_{key}{v}_s42")
            r = df[(df.run_id == rid) & (df.rounds_done == df.rounds)]
            if len(r) == 0 and key == "lam" and v == 0.0:
                r = df[(df.run_id == "acn_dyn_sam_l0_R200")]
            a, b = ms(r.final_acc) if len(r) else (np.nan, np.nan)
            ys.append(a); es.append(b)
            out_d.setdefault("sens_points", {})[f"{key}={v}"] = (None if np.isnan(a) else float(a), rid)
        ax.errorbar(values, ys, yerr=es, marker="o", capsize=2, lw=1.2, color="#d62728")
        ax.set_xlabel(xlabel)
        ax.set_xscale(xs)
        ax.set_xticks(values)
        ax.set_xticklabels([str(v) for v in values])
        ax.minorticks_off()
        out_d[key] = {str(v): (None if np.isnan(y) else float(y)) for v, y in zip(values, ys)}
    axes[0].set_ylabel("Top-1 test accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, out), bbox_inches="tight")
    plt.close(fig)
    return out_d


# ----------------------------------------------------------------------------- statistics
def friedman_nemenyi(df, model, methods, rounds, out_tab, out_fig):
    rows, names = [], []
    for ds, pt, _ in SETTINGS:
        for s in MAIN_SEEDS:
            vals = []
            for m in methods:
                r = sel(df, model=model, dataset=ds, partition=pt, method=m, seed=s, rounds=rounds)
                r = r[r.run_id.str.startswith("main_")]
                vals.append(r.final_acc.iloc[0] if len(r) else np.nan)
            if not np.isnan(vals).any():
                rows.append(vals)
                names.append(f"{ds}-{pt}-s{s}")
    if not rows:
        return None
    data = np.array(rows)
    k, n = len(methods), data.shape[0]
    fr = stats.friedmanchisquare(*[data[:, j] for j in range(k)])
    q = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    ranks = (np.argsort(np.argsort(-data, axis=1), axis=1) + 1).mean(0)
    lines = ["\\toprule", "Method & Mean rank & Accuracy (\\%) \\\\", "\\midrule"]
    for j in np.argsort(ranks):
        lines.append(f"{LABEL[methods[j]]} & {ranks[j]:.2f} & {data[:, j].mean():.2f} \\\\")
    pval = "<0.001" if fr.pvalue < 1e-3 else f"={fr.pvalue:.3f}"
    lines += ["\\midrule", f"\\multicolumn{{3}}{{l}}{{Friedman $\\chi^2_F({k - 1})={fr.statistic:.1f}$, $p{pval}$ ({n} blocks); "
              f"Nemenyi CD ($\\alpha=0.05$) $={cd:.2f}$}} \\\\"]
    write_table(out_tab, "lrr", lines)
    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    ax.set_xlim(0.5, k + 0.5)
    ax.axhline(0, color="k", lw=1)
    ax.set_yticks([])
    ax.set_xticks(range(1, k + 1))
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=2, pad=2)
    order = np.argsort(ranks)
    level, prev = 0, -10.0
    for j in order:                                   # labels of close ranks are staggered
        r = ranks[j]
        level = level + 1 if (r - prev) < 0.55 else 0
        level = min(level, 3)
        prev = r
        y = -0.18 - 0.26 * level
        ax.plot([r, r], [0, y], color="k", lw=0.6)
        ax.plot(r, 0, "o", color=COLOR.get(methods[j], "k"), ms=4, zorder=3)
        ax.text(r, y - 0.04, LABEL[methods[j]], ha="center", va="top", fontsize=7.5)
    best = ranks.min()
    ax.plot([best, best + cd], [0.22, 0.22], color="#d62728", lw=2.2)
    for xx in (best, best + cd):
        ax.plot([xx, xx], [0.16, 0.28], color="#d62728", lw=1)
    ax.text(best + cd / 2, 0.3, f"CD = {cd:.2f}", ha="center", va="bottom", color="#d62728", fontsize=8)
    ax.set_ylim(-1.25, 0.5)
    ax.grid(False)
    fig.savefig(os.path.join(FIG, out_fig), bbox_inches="tight")
    plt.close(fig)
    return {"friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue), "n_blocks": int(n), "cd": float(cd),
            "mean_ranks": {LABEL[methods[j]]: float(ranks[j]) for j in range(k)},
            "mean_acc": {LABEL[methods[j]]: float(data[:, j].mean()) for j in range(k)}}


def hyperparam_table(df):
    """Hyper-parameter selection on the validation seed (42), from the pilot runs listed below."""
    def acc(rid):
        r = df[df.run_id == rid]
        if len(r) == 0 or r.rounds_done.iloc[0] < r.rounds.iloc[0]:
            return None
        return float(r.final_acc.iloc[0])
    rows = ["\\toprule", "Method & Hyper-parameter & Values tried (top-1 accuracy, seed 42) & Chosen \\\\", "\\midrule"]
    specs = [
        ("\\fedavg{}", "$\\eta$", [("zcnn_fedavg_lr0.05", "0.05"), ("zcnn_fedavg", "0.1")], "zcnn_fedavg"),
        ("FedProx", "$\\mu$", [("zcnn_fedprox", "0.01 (diverged)"), ("main_cnn_cifar10_dir0.1_s42_fedprox", "0.1 (200 rounds)")],
         "main_cnn_cifar10_dir0.1_s42_fedprox"),
        ("SCAFFOLD", "$\\eta$", [(None, "0.1 (collapses after 50--150 rounds)"),
                                  ("main_cnn_cifar10_dir0.1_s42_scaffold", "0.03")], "main_cnn_cifar10_dir0.1_s42_scaffold"),
        ("FedDyn", "$(\\alpha,\\eta)$", [("zcnn_feddyn", "(0.1, 0.05)"), ("zcnn_feddyn_a0.03", "(0.03, 0.1)"),
                                          ("zcnn_feddyn_a0.03_lr0.05", "(0.03, 0.05)")], "zcnn_feddyn_a0.03_lr0.05"),
        ("FedExP", "$\\eta$", [("zcnn_fedexp", "0.1"), ("main_cnn_cifar10_dir0.1_s42_fedexp", "0.05 (200 rounds)")],
         "main_cnn_cifar10_dir0.1_s42_fedexp"),
        ("FedSAM", "$\\eta$", [("zcnn_fedsam_lr0.05", "0.05"), ("zcnn_fedsam", "0.1")], "zcnn_fedsam"),
        ("\\ours{}", "$\\lambda$ (200 rounds)", [("acn_dyn_sam_l0_R200", "0"), ("dcn_dyn_idio_l0.25", "0.25"),
                                                   ("acn_dyn_idio_l0.5_R200", "0.5"), ("acn_dyn_idio_l0.75_R200", "0.75"),
                                                   ("dcn_dyn_idio_l1.0", "1.0")], "acn_dyn_idio_l0.5_R200"),
        ("\\ours{}", "$\\rho$ (200 rounds)", [("sens_cnn_cifar10_rho0.01_s42", "0.01"), ("dcn_dyn_idio_l0.5_r0.025", "0.025"),
                                               ("main_cnn_cifar10_dir0.1_s42_ours", "0.05"), ("sens_cnn_cifar10_rho0.1_s42", "0.1")],
         "main_cnn_cifar10_dir0.1_s42_ours"),
        ("\\ours{}", "$\\alpha$ (200 rounds)", [("sens_cnn_cifar10_alpha0.01_s42", "0.01"), ("main_cnn_cifar10_dir0.1_s42_ours", "0.03"),
                                                 ("sens_cnn_cifar10_alpha0.1_s42", "0.1")], "main_cnn_cifar10_dir0.1_s42_ours"),
    ]
    numbers = {}
    for meth, hp, items, chosen in specs:
        cells = []
        for rid, lab in items:
            a = acc(rid) if rid else None
            cells.append(f"{lab} ({a:.2f})" if a is not None else lab)
            numbers[f"{meth}|{hp}|{lab}"] = a
        rows.append(f"{meth} & {hp} & {', '.join(cells)} & {dict((r, l) for r, l in items)[chosen]} \\\\")
    write_table("hyperparameters.tex", "llll", rows, full=False)
    return numbers


# ============================================================================ v3: additional figures
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def _legend_below(fig, axes, ncol=None, rect=(0, 0.1, 1, 1)):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol or len(h), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=rect)


def data_distribution_fig():
    """Label-count matrices (clients x classes) of the partitions used in the paper (seed 42)."""
    from matplotlib.colors import LogNorm
    p = os.path.join(RES, "viz_partitions.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    specs = [("dir0.5", "(a) CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.5$"), ("dir0.1", "(b) CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.1$"),
             ("shards2", "(c) CIFAR-10, 2 shards"), ("c100_dir0.1", "(d) CIFAR-100, $\\alpha_{\mathrm{Dir}}=0.1$")]
    specs = [(k, t) for k, t in specs if k in d.files]
    fig, axes = plt.subplots(1, len(specs), figsize=(3.0 * len(specs), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (k, title) in zip(axes, specs):
        mat = np.ma.masked_equal(d[k], 0)
        im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=LogNorm(vmin=1, vmax=500), interpolation="nearest")
        nc = d[k].shape[1]
        ax.set_title(title)
        ax.set_xlabel("Class index")
        ax.set_xticks([0, nc // 2, nc - 1])
        ax.set_yticks([0, 49, 99])
        ax.grid(False)
    axes[0].set_ylabel("Client index")
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02, ticks=[1, 10, 100, 500])
    cb.set_label("samples of the class held by the client")
    fig.savefig(os.path.join(FIG, "data_distribution.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {k: float((d[k] > 0).sum(1).mean()) for k, _ in specs}


def landscape_fig():
    """Filter-normalised loss landscape around the final global models (Li et al., 2018)."""
    p, s = os.path.join(RES, "viz_landscape.npz"), os.path.join(RES, "viz_summary.json")
    if not (os.path.exists(p) and os.path.exists(s)):
        return None
    d, summ = np.load(p), json.load(open(s))
    grid = d["grid"]
    names = [(k, LABEL[k]) for k in ("fedavg", "feddyn", "ours") if k in d.files]
    Z = np.stack([d[k] for k, _ in names])
    c = len(grid) // 2
    levels = np.linspace(np.floor(Z.min() * 20) / 20, np.ceil(Z.max() * 20) / 20, 19)
    fig, axes = plt.subplots(1, len(names), figsize=(3.5 * len(names), 3.0))
    axes = np.atleast_1d(axes)
    for ax, (k, lab) in zip(axes, names):
        z = d[k].T
        cf = ax.contourf(grid, grid, z, levels=levels, cmap="viridis_r", extend="both")
        ax.contour(grid, grid, z, levels=levels[::3], colors="k", linewidths=0.4)
        ax.plot(0, 0, marker="*", color="#ff3b30", markersize=11, linestyle="none", zorder=5)
        ax.set_title(f"{lab}  (sharpness {summ['landscape_' + k]['sharpness_full']:.2f})")
        ax.set_xlabel("direction $\\delta_1$ (filter-normalised)")
        ax.set_ylabel("direction $\\delta_2$")
        ax.grid(False)
    cb = fig.colorbar(cf, ax=axes.tolist(), fraction=0.025, pad=0.02)
    cb.set_label("test cross-entropy loss")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    fig.savefig(os.path.join(FIG, "landscape.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {LABEL[k]: summ["landscape_" + k] for k, _ in names}


def tsne_fig():
    p, s = os.path.join(RES, "viz_tsne.npz"), os.path.join(RES, "viz_summary.json")
    if not (os.path.exists(p) and os.path.exists(s)):
        return None
    d, summ = np.load(p), json.load(open(s))
    y = d["y"]
    names = [(k, LABEL[k]) for k in ("fedavg", "feddyn", "ours") if k in d.files]
    fig, axes = plt.subplots(1, len(names), figsize=(3.7 * len(names), 3.6))
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("tab10")
    for ax, (k, lab) in zip(axes, names):
        z = d[k]
        for cls in range(10):
            m = y == cls
            ax.scatter(z[m, 0], z[m, 1], s=1.5, color=cmap(cls), alpha=0.6, linewidths=0, label=CIFAR10_CLASSES[cls])
        ax.set_title(f"{lab}  (final-round test accuracy {100 * summ['tsne_' + k]['test_acc']:.1f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE dimension 1")
        ax.set_ylabel("t-SNE dimension 2")
        ax.grid(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=10, frameon=False, markerscale=6, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "tsne.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {LABEL[k]: summ["tsne_" + k] for k, _ in names}


def loss_curves_fig(df, model, rounds):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9))
    axes = axes.ravel()
    for ax, (ds, pt, title) in zip(axes, SETTINGS):
        for m in ["fedavg", "fedprox", "feddyn", "fedsam", "ours"]:
            r = sel(df, model=model, dataset=ds, partition=pt, method=m, rounds=rounds)
            r = r[r.run_id.str.startswith("main_")]
            if len(r) == 0:
                continue
            mu, sd, n = curve(r, "loss", 5)
            x = np.arange(1, n + 1)
            ax.plot(x, mu, label=LABEL[m], color=COLOR[m], lw=1.4, ls="--" if m == "ours" else "-")
            if not (r.final_acc < 20).any():        # the band is omitted for methods with a diverged seed (loss not defined)
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.10, lw=0)
        ax.set_title(title)
        ax.set_xlabel("Communication round")
        ax.set_ylabel("Test cross-entropy loss")
        ax.set_xlim(0, None)
    for ax in axes[::2]:
        ax.set_ylabel("Test cross-entropy loss")
    _legend_below(fig, list(axes))
    fig.savefig(os.path.join(FIG, f"loss_{model}.pdf"), bbox_inches="tight")
    plt.close(fig)


def ablation_fig(df, numbers, model):
    items = list(numbers["ablation"].items())
    labels = ["FedSID\n(full)", "w/o drift\nsteering", "w/o dynamic\nregulariser", "consensus\ndirection",
              "1-bit\ndirection", "anisotropic\npenalty"][:len(items)]
    c10 = [v["cifar10"][0] if v["cifar10"][2] else np.nan for _, v in items]
    c100 = [v["cifar100"][0] if v["cifar100"][2] else np.nan for _, v in items]
    ref = {}
    for ds in ("cifar10", "cifar100"):
        r = df[(df.run_id == f"main_{model}_{ds}_dir0.1_s42_feddyn") & (df.rounds_done == df.rounds)]
        ref[ds] = float(r.final_acc.iloc[0]) if len(r) else np.nan
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    b1 = ax.bar(x - w / 2, c10, w, color="#d62728", label="CIFAR-10")
    b2 = ax.bar(x + w / 2, c100, w, color="#1f77b4", label="CIFAR-100")
    for bars, vals in ((b1, c10), (b2, c100)):
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(ref["cifar10"], color="#d62728", ls=":", lw=1)
    ax.axhline(ref["cifar100"], color="#1f77b4", ls=":", lw=1)
    ax.text(-0.5, ref["cifar10"], "FedDyn (seed 42)", color="#d62728", ha="right", va="center", fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=1.0))
    ax.text(-0.5, ref["cifar100"], "FedDyn (seed 42)", color="#1f77b4", ha="right", va="center", fontsize=6.5, bbox=dict(fc="white", ec="none", alpha=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Top-1 test accuracy (%), 200 rounds")
    ax.set_ylim(30, 84)
    ax.set_xlim(-1.45, len(labels) - 0.5)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"ablation_{model}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {"cifar10": c10, "cifar100": c100, "feddyn_reference": ref}


def efficiency_fig(df, model, rounds, targets=(60, 65, 70)):
    """(a) rounds needed to reach a target accuracy on CIFAR-10 alpha=0.1 (5-round mean, averaged over seeds);
    (b) measured wall-clock of a 200-round run per method (shared GPUs, indicative)."""
    methods = MAIN
    reach = {LABEL[m]: [] for m in methods}
    for m in methods:
        r = sel(df, model=model, dataset="cifar10", partition="dir0.1", method=m, rounds=rounds)
        r = r[r.run_id.str.startswith("main_")]
        for tgt in targets:
            vals = []
            for acc in r.acc:
                a = pd.Series(acc).rolling(5, min_periods=1).mean().values
                idx = np.where(a >= tgt)[0]
                vals.append((idx[0] + 1) if len(idx) else np.nan)
            # a target counts as reached only if every seed reaches it within the horizon
            reach[LABEL[m]].append(None if (not vals or any(np.isnan(vals))) else float(np.mean(vals)))
    plt.rcParams.update({"font.size": 12, "legend.fontsize": 9.5})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    ax = axes[0]
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        raw = reach[LABEL[m]]
        vals = [v if v is not None else 200 for v in raw]
        bars = ax.bar(np.arange(len(targets)) + (i - len(methods) / 2) * w + w / 2, vals, w, color=COLOR[m], label=LABEL[m])
        for b, v, r_ in zip(bars, vals, raw):
            if r_ is None:                       # not reached in every seed: hatched bar of full height
                b.set_hatch("///")
                b.set_alpha(0.25)
                ax.text(b.get_x() + b.get_width() / 2, 203, "n/r", ha="center", va="bottom", fontsize=6.5)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([f"{t}%" for t in targets])
    ax.set_xlabel("Target top-1 accuracy (CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.1$)")
    ax.set_ylabel("Communication rounds needed")
    ax.set_title("(a) Rounds to reach a target accuracy in every seed (n/r: not reached in 200 rounds)", fontsize=9)
    ax.set_ylim(0, 235)
    ax = axes[1]
    t = df[(df.model == model) & (df.rounds == rounds) & df.run_id.str.startswith("main_")]
    mins = [float(sel(t, method=m).time_min.mean()) if len(sel(t, method=m)) else np.nan for m in methods]
    bars = ax.bar(np.arange(len(methods)), mins, 0.65, color=[COLOR[m] for m in methods])
    for b, v in zip(bars, mins):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([LABEL[m] for m in methods], rotation=20)
    ax.set_ylabel("Wall-clock minutes per 200-round run")
    ax.set_title("(b) Measured run time on a shared H100 node (indicative)")
    ax.legend(handles=bars, labels=[LABEL[m] for m in methods], frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"efficiency_{model}.pdf"), bbox_inches="tight")
    plt.close(fig)
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 7.5})
    return {"rounds_to_target": reach, "targets": list(targets), "minutes_per_run": {LABEL[m]: v for m, v in zip(methods, mins)}}


def graphical_abstract(numbers):
    """Three-panel graphical abstract: problem -> method -> result (the bars use the real main-table numbers)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), gridspec_kw={"width_ratios": [1.1, 1.2, 0.8]})
    ax = axes[0]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-2.0, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    rng = np.random.RandomState(3)
    for ang in np.linspace(-75, 75, 7):
        v = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color="#9aa0a6", lw=1.4))
    ax.annotate("", (0.22, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=3))
    ax.text(0.0, 1.45, "non-IID clients: updates nearly cancel", ha="center", fontsize=9.5)
    ax.text(0.0, -1.22, "red: consensus $\\bar\\Delta$ (short)", ha="center", color="#d62728", fontsize=8.5)
    ax.text(0.0, -1.7, "grey: client updates $\\Delta_k$ (long); their idiosyncratic parts $d_k=\\Delta_k-\\bar\\Delta$ cancel out", ha="center", fontsize=8, color="#444")
    coh = [v["coherence_second_half"] for v in numbers["update_geometry"].values()]
    idio = f"{100 * (1 - max(coh)):.1f}-{100 * (1 - min(coh)):.1f}%"
    ax.set_title(f"Problem: {idio} of update energy is idiosyncratic drift", fontsize=9.5)
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0.3, 5.6), 9.4, 3.6, fc="#e8f0fe", ec="#1f77b4", lw=1.2))
    ax.text(5, 8.55, "Server", ha="center", fontsize=10, weight="bold", color="#1f77b4")
    ax.text(5, 7.35, "aggregate  $x^{t+1}=x^t+\\bar\\Delta^t+H^t$\ndecompose  $d_k^t=\\Delta_k^t-\\bar\\Delta^t$", ha="center", va="center", fontsize=8.5)
    ax.text(5, 6.15, "store  $u_k=-d_k^t/\\|d_k^t\\|$  and coherence $\\kappa_t$", ha="center", fontsize=8.5)
    for cx in (2.0, 5.0, 8.0):
        ax.add_patch(plt.Rectangle((cx - 1.25, 0.5), 2.5, 2.5, fc="#fff3e0", ec="#e65100", lw=1.2))
        ax.text(cx, 1.75, "client $k$", ha="center", fontsize=9, weight="bold", color="#e65100")
        ax.text(cx, 1.05, "dynamic regulariser\n+ steered SAM step\n$v=(1-\\lambda)\\hat g/\\|\\hat g\\|+\\lambda u_k$", ha="center", va="center", fontsize=6.8)
        ax.annotate("", (cx, 5.55), (cx, 3.05), arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=1.4))
        ax.text(cx + 0.1, 4.3, "$\\theta_k^{t+1}$", fontsize=7.5, color="#1f77b4")
        ax.annotate("", (cx - 0.55, 3.05), (cx - 0.55, 5.55), arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=1.4, ls="--"))
        ax.text(cx - 0.7, 4.3, "$x^{t+1},u_k$", fontsize=7.5, color="#d62728", ha="right")
    ax.set_title("FedSID: the server feeds each client its own drift direction", fontsize=9.5)
    ax = axes[2]
    main = numbers["main"]
    ms = ["fedavg", "feddyn", "ours"]
    vals = [main[m]["cifar10-dir0.1"]["mean"] for m in ms]
    stds = [main[m]["cifar10-dir0.1"]["std"] for m in ms]
    bars = ax.bar(np.arange(3), vals, 0.6, color=[COLOR[m] for m in ms], yerr=stds, capsize=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["FedAvg", "FedDyn", "FedSID"], fontsize=9)
    ax.set_ylim(60, 80)
    ax.set_ylabel("Top-1 accuracy (%)\nCIFAR-10, Dir(0.1), 200 rounds", fontsize=8.5)
    gains = [main["ours"][k]["mean"] - main["feddyn"][k]["mean"] for k in ("cifar10-dir0.1", "cifar10-dir0.5", "cifar100-dir0.1")]
    nbest = sum(1 for k in ("cifar10-dir0.1", "cifar10-dir0.5", "cifar10-shards2", "cifar100-dir0.1")
                if main["ours"][k]["mean"] >= max(main[m][k]["mean"] for m in main if main[m][k]["n"] > 0))
    ax.set_title(f"Best accuracy in {nbest} of 4 settings\n(+{min(gains):.1f} to +{max(gains):.1f} points over FedDyn)", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "graphical_abstract.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "graphical_abstract.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def pairwise_test(df, model, R):
    """Paired Wilcoxon signed-rank test of 'ours' vs each baseline over the twelve setting/seed blocks."""
    from scipy import stats as st
    rows = ["\\toprule", "Baseline & Blocks & Wins--losses & Mean $\\Delta$ (pp) & Wilcoxon $p$ \\\\", "\\midrule"]
    rec = {}
    ours = {}
    for ds, pt, _ in SETTINGS:
        for s in MAIN_SEEDS:
            r = sel(df, model=model, dataset=ds, partition=pt, method="ours", seed=s, rounds=R)
            r = r[r.run_id.str.startswith("main_")]
            ours[(ds, pt, s)] = float(r.final_acc.iloc[0]) if len(r) else np.nan
    for m in ["fedavg", "fedprox", "scaffold", "feddyn", "feddc", "ghbm", "fedexp", "fedsam"]:
        d = []
        for ds, pt, _ in SETTINGS:
            for s in MAIN_SEEDS:
                r = sel(df, model=model, dataset=ds, partition=pt, method=m, seed=s, rounds=R)
                r = r[r.run_id.str.startswith("main_")]
                b = float(r.final_acc.iloc[0]) if len(r) else np.nan
                a = ours.get((ds, pt, s), np.nan)
                if not np.isnan(a) and not np.isnan(b):
                    d.append(a - b)
        d = np.asarray(d)
        wins, losses = int((d > 0).sum()), int((d < 0).sum())
        p = st.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
        rows.append(f"{LABEL[m]} & {len(d)} & {wins}--{losses} & {d.mean():+.2f} & {p:.4f} \\\\")
        rec[LABEL[m]] = {"n": int(len(d)), "wins": wins, "losses": losses, "mean_diff": float(d.mean()), "wilcoxon_p": float(p)}
    write_table(f"pairwise_{model}.tex", "lccrr", rows)
    return rec


def longhorizon_table(df, model):
    """R=300 comparison on the three discriminating settings (mean +/- std over 3 seeds)."""
    LONG_SET = [("cifar10", "dir0.1"), ("cifar10", "shards2"), ("cifar100", "dir0.1")]
    rows = ["\\toprule", "Setting (300 rounds) & FedAvg & FedDyn & \\ours{} \\\\", "\\midrule"]
    rec = {}
    for ds, pt in LONG_SET:
        cells = []
        for m in ["fedavg", "feddyn", "ours"]:
            r = df[(df.run_id.str.startswith("long_")) & (df.model == model) & (df.dataset == ds) & (df.partition == pt) & (df.method == m)]
            cells.append(fmt(*ms(r.final_acc), seeds=len(r)) if len(r) else "--")
            rec[f"{ds}-{pt}-{LABEL[m]}"] = (float(ms(r.final_acc)[0]) if len(r) else None, int(len(r)))
        short = {"cifar10": "C10", "cifar100": "C100"}[ds] + (", $\\alpha_{\mathrm{Dir}}{=}" + pt[3:] + "$" if pt.startswith("dir") else ", 2 shards")
        rows.append(f"{short} & " + " & ".join(cells) + " \\\\")
    write_table("longhorizon.tex", "lccc", rows)
    return rec


def extra_dataset_table(df, model, ds, out_name, n_cls=None):
    """A third/fourth dataset (SVHN / EMNIST), Dirichlet 0.1, 200 rounds, mean +/- std over seeds."""
    pretty = "SVHN" if ds == "svhn" else "EMNIST"
    rows = ["\\toprule", "Method & Top-1 accuracy (\\%), " + pretty + ", $\\alpha_{\\mathrm{Dir}}{=}0.1$ \\\\", "\\midrule"]
    rec = {}
    for m in ["fedavg", "feddyn", "fedsam", "ours"]:
        r = df[(df.run_id.str.startswith("main_")) & (df.model == model) & (df.dataset == ds) & (df.method == m)]
        rows.append(f"{LABEL[m]} & " + (fmt(*ms(r.final_acc), seeds=len(r)) if len(r) else "--") + " \\\\")
        rec[LABEL[m]] = (float(ms(r.final_acc)[0]) if len(r) else None, int(len(r)))
    write_table(out_name, "lc", rows)
    return rec


def drift_prop_negative(df, model):
    """The adaptive drift-proportional steering weight (lambda_k = lambda * r_k) was tested and did not help."""
    out = {}
    for ds, pt in [("cifar10", "dir0.1"), ("cifar10", "shards2")]:
        base = df[df.run_id == f"main_{model}_{ds}_{pt}_s42_ours"]
        dpr = df[df.run_id == f"dp_{model}_{ds}_{pt}_s42_ours"]
        out[f"{ds}-{pt}"] = {"base": float(base.final_acc.iloc[0]) if len(base) else None,
                              "drift_prop": float(dpr.final_acc.iloc[0]) if len(dpr) else None}
    return out


def skew_table(df, model):
    """Quantity skew (Dirichlet 0.1 with unequal client sizes) and feature skew (IID labels + per-client colour jitter)."""
    rows = ["\\toprule", "Method & Quantity skew & Feature skew \\\\", "\\midrule"]
    rec = {}
    for m in ["fedavg", "feddyn", "fedsam", "ours"]:
        q = df[(df.run_id.str.startswith("qskew_")) & (df.model == model) & (df.method == m)]
        f = df[(df.run_id.str.startswith("fskew_")) & (df.model == model) & (df.method == m)]
        rows.append(LABEL[m] + " & " + (fmt(*ms(q.final_acc), seeds=len(q)) if len(q) else "--") + " & "
                    + (fmt(*ms(f.final_acc), seeds=len(f)) if len(f) else "--") + " \\\\")
        rec[LABEL[m]] = {"quantity": (float(ms(q.final_acc)[0]) if len(q) else None, int(len(q))),
                          "feature": (float(ms(f.final_acc)[0]) if len(f) else None, int(len(f)))}
    write_table("skew.tex", "lcc", rows)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--rounds", type=int, default=200)
    a = ap.parse_args()
    model, R = a.model, a.rounds
    df = load_all()
    if df.empty:
        raise SystemExit("no results found")
    numbers = {"n_runs_total": int(len(df))}
    # ---- main table / curves / statistics
    numbers["main"] = main_table(df, model, MAIN, f"main_{model}.tex", R)
    conv_fig(df, model, MAIN, f"conv_{model}.pdf", SETTINGS, R)
    numbers["stats"] = friedman_nemenyi(df, model, MAIN, R, f"stats_{model}.tex", f"cd_{model}.pdf")
    numbers["pairwise"] = pairwise_test(df, model, R)
    # ---- ablation (Dir 0.1, both data sets, 3 seeds)
    variants = [("\\ours{} (full)", "main_.*_dir0.1_s(42|123|456)_ours"), ("\\qquad w/o drift steering ($\\lambda=0$)", "abl_.*_nosteer"),
                ("\\qquad w/o dynamic regulariser (steered SAM + \\fedavg{})", "abl_.*_nofeddyn"),
                ("\\qquad consensus instead of idiosyncratic direction", "abl_.*_consensus"),
                ("\\qquad 1-bit quantised direction", "abl_.*_signq"),
                ("\\qquad anisotropic penalty instead of SAM ($\\omega{=}1$, $\\rho{=}0$)", "dcn_dyn_aniso_k1.0_r0.*")]
    rows = ["\\toprule", "Variant & CIFAR-10 & CIFAR-100 \\\\", "\\midrule"]
    numbers["ablation"] = {}
    for lab, pat in variants:
        p = pat
        c10 = variant_cell(df, p, model, "cifar10")
        c100 = variant_cell(df, p, model, "cifar100")
        rows.append(lab + " & " + (fmt(*c10[:2], seeds=c10[2]) if c10[2] else "--") + " & " +
                    (fmt(*c100[:2], seeds=c100[2]) if c100[2] else "--") + " \\\\")
        numbers["ablation"][lab] = {"cifar10": c10, "cifar100": c100}
    write_table(f"ablation_{model}.tex", "lcc", rows)
    # ---- SAM family (CIFAR-10, Dir 0.1, 3 seeds)
    rows = ["\\toprule", "Method & CIFAR-10, $\\alpha_{\mathrm{Dir}}=0.1$ \\\\", "\\midrule"]
    numbers["samfamily"] = {}
    for m, lab, pat in [("fedsam", "FedSAM", "main_.*_fedsam"), ("mofedsam", "MoFedSAM", "samf_.*_mofedsam"),
                        ("feddyn", "FedDyn", "main_.*_feddyn"), ("ours", "FedSID", "main_.*_ours")]:
        c10 = variant_cell(df, pat, model, "cifar10")
        rows.append(lab + " & " + (fmt(*c10[:2], seeds=c10[2]) if c10[2] else "--") + " \\\\")
        numbers["samfamily"][lab] = {"cifar10": c10}
    write_table(f"samfamily_{model}.tex", "lc", rows)
    # ---- sensitivity
    numbers["sensitivity"] = sensitivity_fig(df, model, R, f"sensitivity_{model}.pdf")
    # ---- participation (CIFAR-10, Dir 0.1; 5 %, 10 % and 50 % of the clients per round, mean +/- std over seeds)
    rows = ["\\toprule", "Clients per round & 5\\% (5) & 10\\% (10) & 50\\% (50) \\\\", "\\midrule"]
    numbers["participation"] = {}
    for m in ["fedavg", "fedsam", "feddyn", "ours"]:
        cells, rec = [], {}
        for fr in [0.05, 0.1, 0.5]:
            if fr == 0.1:
                r = sel(df, model=model, dataset="cifar10", partition="dir0.1", method=m, rounds=R)
                r = r[r.run_id.str.startswith("main_")]
            else:
                r = sel(df, model=model, dataset="cifar10", partition="dir0.1", method=m, frac=fr, rounds=R)
                r = r[r.run_id.str.startswith("part_")]
            cells.append(fmt(*ms(r.final_acc), seeds=len(r)) if len(r) else "--")
            rec[str(fr)] = (float(ms(r.final_acc)[0]) if len(r) else None, int(len(r)))
        rows.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
        numbers["participation"][LABEL[m]] = rec
    write_table(f"participation_{model}.tex", "lccc", rows)
    # ---- motivation, partition statistics, timing
    numbers["diagnostics"] = motivation_fig(df, model, R, "motivation.pdf")
    rows, numbers["partition"] = ["\\toprule", "Setting & samples/client & classes per client & label entropy \\\\", "\\midrule"], {}
    for ds, pt, lab in SETTINGS:
        r = sel(df, model=model, dataset=ds, partition=pt, method="fedavg", seed=42, rounds=R)
        r = r[r.run_id.str.startswith("main_")]
        if len(r) == 0:
            continue
        ps = r.pstats.iloc[0]
        rows.append(f"{lab} & {ps['size_min']}--{ps['size_max']} & {ps['classes_per_client_mean']:.1f} & {ps['label_entropy_mean']:.2f} \\\\")
        numbers["partition"][f"{ds}-{pt}"] = ps
    write_table("partition.tex", "lccc", rows)
    geo = {}
    for ds, pt, lab in SETTINGS:
        r = sel(df, model=model, dataset=ds, partition=pt, method="fedavg", rounds=R)
        r = r[r.run_id.str.startswith("main_")]
        if len(r) == 0:
            continue
        coh = np.concatenate([np.asarray(x, dtype=float)[len(x) // 2:] for x in r.coherence])
        idr = np.concatenate([np.asarray(x, dtype=float)[len(x) // 2:] for x in r.idio_ratio])
        cs = np.concatenate([np.asarray(x, dtype=float)[len(x) // 2:] for x in r.cos_align])
        geo[f"{ds}-{pt}"] = {"coherence_second_half": float(np.nanmean(coh)), "idio_ratio_second_half": float(np.nanmean(idr)),
                             "cos_align_second_half": float(np.nanmean(cs))}
    numbers["update_geometry"] = geo
    t = df[(df.model == model) & (df.rounds == R) & df.run_id.str.startswith("main_")]
    numbers["minutes_per_run"] = {LABEL[m]: float(sel(t, method=m).time_min.mean()) for m in MAIN if len(sel(t, method=m))}
    numbers["hyperparameters"] = hyperparam_table(df)
    # ---- per-seed results of the main comparison
    rows = ["\\toprule", "Setting & Seed & FedAvg & FedDyn & FedSAM & \\ours{} \\\\"]
    perseed = {}
    for ds, pt, lab in SETTINGS:
        rows.append("\\midrule")
        short = {"cifar10": "C10", "cifar100": "C100"}[ds] + (", $\\alpha_{\mathrm{Dir}}{=}" + str(pt[3:]) + "$" if pt.startswith("dir") else ", 2 shards")
        for s in MAIN_SEEDS:
            cells = []
            for m in ["fedavg", "feddyn", "fedsam", "ours"]:
                r = sel(df, model=model, dataset=ds, partition=pt, method=m, seed=s, rounds=R)
                r = r[r.run_id.str.startswith("main_")]
                cells.append(f"{r.final_acc.iloc[0]:.2f}" if len(r) else "--")
                perseed[f"{ds}-{pt}-{s}-{LABEL[m]}"] = (float(r.final_acc.iloc[0]) if len(r) else None)
            rows.append(f"{short} & {s} & " + " & ".join(cells) + " \\\\")
    write_table("perseed.tex", "llcccc", rows)
    numbers["perseed"] = perseed
    # ---- ResNet-18 (single seed, 100 rounds)
    rows = ["\\toprule", "Method & Top-1 accuracy (\\%), 100 rounds \\\\", "\\midrule"]
    numbers["resnet"] = {}
    for m in ["fedavg", "feddyn", "fedsam", "ours"]:
        r = df[(df.run_id.str.startswith("resnet300_")) & (df.run_id.str.endswith("_" + m)) & (df.model == "resnet18gn")]
        rows.append(LABEL[m] + " & " + (fmt(*ms(r.final_acc), seeds=len(r)) if len(r) else "--") + " \\\\")
        numbers["resnet"][LABEL[m]] = (float(ms(r.final_acc)[0]) if len(r) else None, int(len(r)))
    write_table("resnet.tex", "lc", rows)
    # ---- v3 figures
    numbers["data_distribution"] = data_distribution_fig()
    numbers["landscape"] = landscape_fig()
    numbers["tsne"] = tsne_fig()
    numbers["longhorizon"] = longhorizon_table(df, model)
    numbers["svhn"] = extra_dataset_table(df, model, "svhn", "svhn.tex")
    numbers["emnist"] = extra_dataset_table(df, model, "emnist", "emnist.tex")
    numbers["skew"] = skew_table(df, model)
    numbers["drift_prop"] = drift_prop_negative(df, model)
    loss_curves_fig(df, model, R)
    numbers["ablation_fig"] = ablation_fig(df, numbers, model)
    numbers["efficiency"] = efficiency_fig(df, model, R)
    graphical_abstract(numbers)
    json.dump(numbers, open(os.path.join(ROOT, "paper", "numbers.json"), "w"), indent=1, default=str)
    print(json.dumps({k: numbers[k] for k in ("stats", "update_geometry", "diagnostics", "minutes_per_run")}, indent=1, default=str))


if __name__ == "__main__":
    main()
