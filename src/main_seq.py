"""Federated learning benchmark - entry point.

One run = one process on one GPU.  The whole dataset is kept on the GPU; each round
(1) samples clients, (2) runs their local solvers sequentially (see client.py) and
(3) applies the server rule (see server.py), then evaluates the global model.

Example:
    python3 src/main.py --method ours --dataset cifar10 --partition dir --alpha_dir 0.1 \
                        --rho 0.05 --lam 0.5 --rounds 100 --seed 42
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import ClientState, flat_to_views, local_update  # noqa: E402
from data import load_dataset, partition_labels, partition_stats  # noqa: E402
from models import build_model  # noqa: E402
from server import ServerState, server_update  # noqa: E402
from utils import copy_into, flat_list, get_logger, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Federated learning benchmark")
    # --- federated setup -------------------------------------------------------
    p.add_argument("--method", default="fedavg",
                   choices=["fedavg", "fedprox", "scaffold", "feddyn", "fedexp", "fedsam", "fedasam",
                            "mofedsam", "ours"])
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "svhn"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--partition", default="dir", choices=["dir", "shards", "iid"])
    p.add_argument("--alpha_dir", type=float, default=0.1, help="Dirichlet concentration (label skew)")
    p.add_argument("--shards", type=int, default=2, help="shards per client for --partition shards")
    p.add_argument("--n_clients", type=int, default=100)
    p.add_argument("--frac", type=float, default=0.1, help="fraction of clients sampled per round")
    p.add_argument("--E", type=int, default=5, help="local epochs")
    p.add_argument("--B", type=int, default=50, help="local batch size")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--model", default="resnet18gn", choices=["resnet18gn", "cnn"])
    # --- optimisation ----------------------------------------------------------
    p.add_argument("--lr", type=float, default=0.1, help="local step size")
    p.add_argument("--wd", type=float, default=5e-4, help="weight decay")
    p.add_argument("--lr_decay", type=float, default=1.0, help="multiplicative lr decay per round")
    p.add_argument("--server_lr", type=float, default=1.0)
    p.add_argument("--clip", type=float, default=0.0, help="global-norm gradient clipping (0 = off)")
    # --- method specific -------------------------------------------------------
    p.add_argument("--alpha", type=float, default=0.1, help="FedDyn regularisation strength")
    p.add_argument("--mu", type=float, default=0.01, help="FedProx proximal coefficient")
    p.add_argument("--rho", type=float, default=0.0, help="SAM neighbourhood size")
    p.add_argument("--sam_dir", default=None, choices=["local", "asam", "momentum", "idio", "consensus"],
                   help="perturbation direction (defaults: local for SAM baselines, idio for ours)")
    p.add_argument("--lam", type=float, default=0.5, help="weight of the server-side direction")
    p.add_argument("--kappa", type=float, default=0.0, help="anisotropic penalty multiplier (0 = off)")
    p.add_argument("--idio_ema", type=float, default=0.0, help="EMA factor for the drift direction (0 = last)")
    p.add_argument("--sign_quant", type=int, default=0, help="1 = sign-quantise the drift direction")
    p.add_argument("--mom_beta", type=float, default=0.9, help="momentum for --sam_dir momentum")
    p.add_argument("--exp_eps", type=float, default=1e-3, help="FedExP stabiliser")
    # --- bookkeeping -----------------------------------------------------------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default="results")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--tag", default=None, help="run id (output file name)")
    p.add_argument("--track_drift", type=int, default=0, help="store drift directions for diagnostics")
    p.add_argument("--compile", type=int, default=0)
    p.add_argument("--eval_bs", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=10)
    return p.parse_args()


def auto_id(a) -> str:
    pt = f"{a.partition}{a.alpha_dir}" if a.partition == "dir" else (f"shards{a.shards}" if a.partition == "shards" else "iid")
    return f"{a.method}_{a.dataset}_{pt}_s{a.seed}"


@torch.no_grad()
def evaluate(model, params, x_flat, x, y, bs=1000):
    copy_into(params, flat_to_views(x_flat, params))
    model.eval()
    correct, loss_sum = 0, 0.0
    for s in range(0, x.shape[0], bs):
        xb = x[s:s + bs].contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
        out = out.float()
        correct += int((out.argmax(1) == y[s:s + bs]).sum())
        loss_sum += float(F.cross_entropy(out, y[s:s + bs], reduction="sum"))
    n = x.shape[0]
    return 100.0 * correct / n, loss_sum / n


def main():
    args = parse_args()
    if args.sam_dir is None:
        args.sam_dir = "idio" if args.method == "ours" else "local"
    if args.method == "fedasam" and args.rho == 0.0:
        args.rho = 0.5
    if args.method in ("fedsam", "mofedsam") and args.rho == 0.0:
        args.rho = 0.05
    if args.method == "fedasam":
        args.sam_dir = "asam"
    if args.method == "mofedsam":
        args.sam_dir = "momentum"
    run_id = args.tag or auto_id(args)
    os.makedirs(args.out, exist_ok=True)
    logger = get_logger(os.path.join(args.log_dir, run_id + ".log"))
    out_path = os.path.join(args.out, run_id + ".json")

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = "cuda"

    # ------------------------------------------------------------------ data
    xtr, ytr, xte, yte, n_cls = load_dataset(args.dataset, args.data_root, device)
    rng = np.random.RandomState(args.seed)
    parts = partition_labels(ytr.cpu().numpy(), args.n_clients, args.partition, args.alpha_dir, args.shards, rng)
    pstats = partition_stats(ytr.cpu().numpy(), parts)
    client_data = [(xtr[idx], ytr[idx]) for idx in parts]
    del xtr, ytr
    torch.cuda.empty_cache()

    # ----------------------------------------------------------------- model
    model = build_model(args.model, n_cls).to(device).to(memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model)
    params = list(model.parameters())
    global_flat = flat_list(params).clone()
    dim = global_flat.numel()
    states = [ClientState() for _ in range(args.n_clients)]
    srv = ServerState(dim, device)
    gen = torch.Generator().manual_seed(args.seed + 12345)
    n_sample = max(1, int(round(args.frac * args.n_clients)))

    logger.info(f"[{run_id}] start | {args.method} | {args.dataset} {args.partition}(alpha={args.alpha_dir}) | "
                f"model={args.model} params={dim} | clients={args.n_clients} per-round={n_sample} E={args.E} B={args.B} | "
                f"rho={args.rho} dir={args.sam_dir} lam={args.lam} kappa={args.kappa} alpha={args.alpha} mu={args.mu} | "
                f"partition: {pstats} | torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")

    hist = {k: [] for k in ["round", "acc", "loss", "lr", "time", "cum_time",
                            "coherence", "cos_align_mean", "idio_ratio_mean", "idio_sq_frac", "mean_sq_norm",
                            "consensus_sq_norm", "gamma", "u_persist_mean", "cos_gu"]}
    t0 = time.time()
    for t in range(args.rounds):
        tr = time.time()
        lr = args.lr * (args.lr_decay ** t)
        sampled = torch.randperm(args.n_clients, generator=gen)[:n_sample].tolist()
        x_views = flat_to_views(global_flat, params)
        thetas, extra = [], []
        for i in sampled:
            copy_into(params, x_views)
            out = local_update(model, params, client_data[i][0], client_data[i][1], args, states[i],
                               ctx={"global": x_views, "x_flat": global_flat, "c": srv.c, "lr": lr, "dim": dim, "round": t})
            thetas.append(out["theta"])
            extra.append(out)
        global_flat, diag = server_update(args.method, global_flat, thetas, args, srv, states, sampled)
        acc, loss = evaluate(model, params, global_flat, xte, yte, args.eval_bs)
        cum = time.time() - t0
        cos_gu = [e["cos_gu"] for e in extra if e["cos_gu"] == e["cos_gu"]]
        cos_gu = float(np.mean(cos_gu)) if cos_gu else float("nan")
        for k, v in [("round", t + 1), ("acc", acc), ("loss", loss), ("lr", lr), ("time", time.time() - tr), ("cum_time", cum),
                     ("coherence", diag.get("coherence")), ("cos_align_mean", diag.get("cos_align_mean")),
                     ("idio_ratio_mean", diag.get("idio_ratio_mean")), ("idio_sq_frac", diag.get("idio_sq_frac")),
                     ("mean_sq_norm", diag.get("mean_sq_norm")), ("consensus_sq_norm", diag.get("consensus_sq_norm")),
                     ("gamma", diag.get("gamma")), ("u_persist_mean", diag.get("u_persist_mean")), ("cos_gu", cos_gu)]:
            hist[k].append(v)
        if t % 5 == 0 or t == args.rounds - 1:
            logger.info(f"[{run_id}] round {t + 1:3d}/{args.rounds} | acc {acc:6.2f} | loss {loss:6.3f} | "
                        f"coh {diag.get('coherence', float('nan')):.3f} | idio {diag.get('idio_ratio_mean', float('nan')):.3f} | "
                        f"{cum / (t + 1):.2f}s/round")

        result = {
            "run_id": run_id, "config": vars(args), "partition_stats": pstats, "n_params": dim,
            "hist": hist,
            "summary": {
                "final_acc": float(np.mean(hist["acc"][-10:])),
                "best_acc": float(np.max(hist["acc"])), "last_acc": float(hist["acc"][-1]),
                "acc_at_50": float(hist["acc"][49]) if len(hist["acc"]) >= 50 else None,
                "acc_at_100": float(hist["acc"][99]) if len(hist["acc"]) >= 100 else None,
                "rounds_done": len(hist["acc"]), "total_time_s": cum,
                "mean_coherence": float(np.nanmean(hist["coherence"])),
                "mean_idio_ratio": float(np.nanmean(hist["idio_ratio_mean"])),
                "mean_cos_gu": float(np.nanmean(hist["cos_gu"])),
                "mean_u_persist": float(np.nanmean(hist["u_persist_mean"])),
            },
            "env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
                    "python": sys.version.split()[0], "cuda": torch.version.cuda,
                    "git_commit": _git_commit()},
        }
        if (t + 1) % args.ckpt_every == 0 or t == args.rounds - 1:
            with open(out_path, "w") as f:
                json.dump(result, f)
    logger.info(f"[{run_id}] FINISHED | final_acc(last10) {result['summary']['final_acc']:.2f} | best "
                f"{result['summary']['best_acc']:.2f} | last {result['summary']['last_acc']:.2f} | "
                f"time {cum / 60:.1f} min")


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       timeout=5).decode().strip()
    except Exception:
        return None


if __name__ == "__main__":
    main()
