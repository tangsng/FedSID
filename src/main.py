"""Federated learning benchmark - entry point.

One run = one process on one GPU.  The whole dataset is kept on the GPU; each round
(1) samples clients, (2) trains all of them simultaneously with the batched local solver of
client.py and (3) applies the server rule of server.py, then evaluates the global model.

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
from client import flat_rows_to_views, flat_to_views, local_update, make_loss_fn, stack_flat  # noqa: E402
from data import load_dataset, partition_labels, partition_stats  # noqa: E402
from models import build_model  # noqa: E402
from server import ServerState, server_update  # noqa: E402
from utils import copy_into, flat_list, get_logger, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Federated learning benchmark")
    # --- federated setup -------------------------------------------------------
    p.add_argument("--method", default="fedavg",
                   choices=["fedavg", "fedprox", "scaffold", "feddyn", "fedexp", "fedsam", "fedasam",
                            "mofedsam", "feddc", "fedehd", "ghbm", "ours", "sid"])
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "svhn", "emnist"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--partition", default="dir", choices=["dir", "shards", "iid"])
    p.add_argument("--alpha_dir", type=float, default=0.1, help="Dirichlet concentration (label skew)")
    p.add_argument("--shards", type=int, default=2, help="shards per client for --partition shards")
    p.add_argument("--balanced", type=int, default=1,
                   help="1: Dirichlet partition with equal client sizes (default); 0: Hsu et al. quantity skew")
    p.add_argument("--feat_skew", type=int, default=0,
                   help="1: per-client colour jitter (brightness offset + contrast scale) for feature skew")
    p.add_argument("--ehd_ch", type=float, default=0.5, help="FedEHD entropy (sign) coefficient lambda_H")
    p.add_argument("--ehd_c2", type=float, default=0.05, help="FedEHD quadratic coefficient lambda_2")
    p.add_argument("--ehd_c3", type=float, default=0.005, help="FedEHD cubic coefficient lambda_3")
    p.add_argument("--ghbm_beta", type=float, default=0.9, help="GHBM momentum coefficient beta")
    p.add_argument("--ghbm_tau", type=int, default=10, help="GHBM momentum window tau (approx 1/participation)")
    p.add_argument("--n_clients", type=int, default=100)
    p.add_argument("--frac", type=float, default=0.1, help="fraction of clients sampled per round")
    p.add_argument("--E", type=int, default=5, help="local epochs (client k runs E*max(1, n_k//B) local steps)")
    p.add_argument("--B", type=int, default=50, help="local batch size")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--model", default="resnet18gn", choices=["resnet18gn", "cnn"])
    # --- optimisation ----------------------------------------------------------
    p.add_argument("--lr", type=float, default=0.1, help="local step size")
    p.add_argument("--wd", type=float, default=5e-4, help="weight decay")
    p.add_argument("--lr_decay", type=float, default=1.0, help="multiplicative lr decay per round")
    p.add_argument("--momentum", type=float, default=0.0, help="local SGD momentum (re-initialised each round)")
    p.add_argument("--server_lr", type=float, default=1.0)
    # --- method specific -------------------------------------------------------
    p.add_argument("--alpha", type=float, default=0.1, help="FedDyn regularisation strength")
    p.add_argument("--alpha_adapt", type=int, default=0, help="1: the server adapts alpha to the measured coherence")
    p.add_argument("--alpha_min", type=float, default=0.01, help="alpha used for coherence <= kappa_lo")
    p.add_argument("--alpha_max", type=float, default=0.1, help="alpha used for coherence >= kappa_hi")
    p.add_argument("--kappa_lo", type=float, default=0.05, help="lower coherence reference")
    p.add_argument("--kappa_hi", type=float, default=0.5, help="upper coherence reference")
    p.add_argument("--coh_ema", type=float, default=0.9, help="smoothing of the coherence signal")
    p.add_argument("--mu", type=float, default=0.01, help="FedProx proximal coefficient")
    p.add_argument("--rho", type=float, default=0.0, help="SAM neighbourhood size")
    p.add_argument("--sam_dir", default=None, choices=["local", "asam", "momentum", "idio", "consensus"],
                   help="perturbation direction (defaults: local for SAM baselines, idio for ours)")
    p.add_argument("--lam", type=float, default=0.5, help="weight of the server-side direction")
    p.add_argument("--kappa", type=float, default=0.0,
                   help="coefficient of the anisotropic penalty kappa/2*<u_k, theta-x>^2 along the drift direction (0 = off)")
    p.add_argument("--idio_ema", type=float, default=0.0, help="EMA factor for the drift direction (0 = last)")
    p.add_argument("--sign_quant", type=int, default=0, help="1 = sign-quantise the drift direction")
    p.add_argument("--drift_prop", type=int, default=0,
                   help="1 = drift-proportional steering: scale lambda by the client's idiosyncratic ratio r_k")
    p.add_argument("--mom_beta", type=float, default=0.9, help="momentum for --sam_dir momentum")
    p.add_argument("--exp_eps", type=float, default=1e-3, help="FedExP stabiliser")
    p.add_argument("--cons_ema", type=float, default=0.0,
                   help=">0: reference the idiosyncratic direction to an EMA of the consensus update (0 = per-round mean)")
    p.add_argument("--server_mom", type=float, default=0.0, help="server momentum for the averaging methods (FedAvgM)")
    # --- bookkeeping -----------------------------------------------------------
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results")
    p.add_argument("--save_model", default="", help="if set, save the final global model to this .pt file")
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--tag", default=None, help="run id (output file name)")
    p.add_argument("--track_drift", type=int, default=0, help="store drift directions for diagnostics")
    p.add_argument("--eval_bs", type=int, default=1000)
    p.add_argument("--ckpt_every", type=int, default=10)
    return p.parse_args()


def auto_id(a) -> str:
    pt = f"{a.partition}{a.alpha_dir}" if a.partition == "dir" else (f"shards{a.shards}" if a.partition == "shards" else "iid")
    return f"{a.method}_{a.dataset}_{pt}_s{a.seed}"


def nanmean(v):
    v = [x for x in v if x is not None and x == x]
    return float(np.mean(v)) if v else float("nan")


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
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = "cuda"

    # ------------------------------------------------------------------ data
    xtr, ytr, xte, yte, n_cls = load_dataset(args.dataset, args.data_root, device)
    rng = np.random.RandomState(args.seed)
    parts = partition_labels(ytr.cpu().numpy(), args.n_clients, args.partition, args.alpha_dir, args.shards, rng,
                             balanced=bool(args.balanced))
    pstats = partition_stats(ytr.cpu().numpy(), parts)
    # clients stored back to back so that a batch for n_s clients is one gather
    if getattr(args, "feat_skew", 0):
        frng = np.random.RandomState(42)
        b = torch.tensor(frng.uniform(-0.6, 0.6, args.n_clients), device=device).float()  # per-client brightness offset
        c = torch.tensor(frng.uniform(0.5, 1.5, args.n_clients), device=device).float()   # per-client contrast scale
        X_all = torch.cat([xtr[p] * c[k] + b[k] for k, p in enumerate(parts)]).contiguous()
    else:
        X_all = torch.cat([xtr[p] for p in parts]).contiguous()
    Y_all = torch.cat([ytr[p] for p in parts])
    sizes = torch.tensor([len(p) for p in parts], device=device, dtype=torch.long)
    offsets = torch.cumsum(sizes, 0) - sizes
    del xtr, ytr
    torch.cuda.empty_cache()

    # ----------------------------------------------------------------- model
    model = build_model(args.model, n_cls).to(device).to(memory_format=torch.channels_last)
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    loss_fn = make_loss_fn(model)
    x_flat = flat_list(params).clone()
    dim = x_flat.numel()
    M = args.n_clients
    need_g = args.method in ("feddyn", "ours")
    need_c = args.method == "scaffold"
    need_hdc = args.method == "feddc"
    need_u = args.sam_dir in ("idio", "consensus") or args.track_drift
    G = {k: torch.zeros(M, *p.shape, device=device) for k, p in zip(names, params)} if need_g else None
    Ck = {k: torch.zeros(M, *p.shape, device=device) for k, p in zip(names, params)} if need_c else None
    HD = torch.zeros(M, dim, device=device) if need_hdc else None               # FedDC per-client drift h_i
    U = torch.zeros(M, dim, device=device) if need_u else None
    has = torch.zeros(M, dtype=torch.bool, device=device) if need_u else None
    R = torch.zeros(M, device=device) if need_u else None            # per-client idiosyncratic ratio r_k (drift-proportional steering)
    srv = ServerState(dim, device)
    gen = torch.Generator().manual_seed(args.seed + 12345)                  # client sampling
    gen_dev = torch.Generator(device=device).manual_seed(args.seed + 777)   # local batches
    n_sample = max(1, int(round(args.frac * M)))
    cur_alpha = args.alpha

    logger.info(f"[{run_id}] start | {args.method} | {args.dataset} {args.partition}(alpha={args.alpha_dir}) | "
                f"model={args.model} params={dim} | clients={M} per-round={n_sample} E={args.E} B={args.B} | "
                f"rho={args.rho} dir={args.sam_dir} lam={args.lam} kappa={args.kappa} alpha={args.alpha} mu={args.mu} | "
                f"partition: {pstats} | torch={torch.__version__} gpu={torch.cuda.get_device_name(0)}")

    hist = {k: [] for k in ["round", "acc", "loss", "lr", "time", "cum_time", "coherence", "cos_align_mean",
                            "idio_ratio_mean", "idio_sq_frac", "mean_sq_norm", "consensus_sq_norm", "gamma",
                            "u_persist_mean", "cos_gu", "alpha_t", "coh_ema"]}
    t0 = time.time()
    result = None
    for t in range(args.rounds):
        tr = time.time()
        lr = args.lr * (args.lr_decay ** t)
        idx = torch.randperm(M, generator=gen)[:n_sample]
        idx_d = idx.to(device)
        n_s = idx.numel()
        x_views = flat_to_views(x_flat, params)
        x_dict = dict(zip(names, x_views))
        theta = {k: x_dict[k].unsqueeze(0).expand(n_s, *p.shape).clone() for k, p in zip(names, params)}
        ctx = {
            "X_all": X_all, "Y_all": Y_all, "sizes": sizes[idx_d], "offsets": offsets[idx_d], "gen": gen_dev,
            "lr": lr, "E": args.E, "x": x_dict, "alpha": cur_alpha,
            "g": {k: G[k][idx_d] for k in names} if need_g else None,
            "c_k": {k: Ck[k][idx_d] for k in names} if need_c else None,
            "c": dict(zip(names, flat_to_views(srv.c, params))) if need_c else None,
            "u": dict(zip(names, flat_rows_to_views(U[idx_d], params))) if need_u else None,
            "has_u": has[idx_d].float() if need_u else None,
            "r": R[idx_d] if (need_u and args.drift_prop) else None,
            "cons_flat": srv.cons_ref if args.method == "sid" else None,
            "cons_norm2": float(srv.cons_ref @ srv.cons_ref) if args.method == "sid" else 0.0,
            "hdc": dict(zip(names, flat_rows_to_views(HD[idx_d], params))) if need_hdc else None,
            "aug_flip": args.dataset != "emnist",
        }
        out = local_update(loss_fn, theta, args, ctx)
        if need_g:
            for k in names:
                G[k][idx_d] = out["g_new"][k]
        if need_c:
            for k in names:
                Ck[k][idx_d] = out["c_new"][k]
        deltas = stack_flat(theta, names) - x_flat
        states = {"dc": out["dc"] if need_c else None, "U": U, "has": has, "R": R, "HD": HD}
        x_flat, diag = server_update(args.method, x_flat, deltas, args, srv, states, idx.tolist())
        cur_alpha = diag.get("alpha_t", args.alpha)
        acc, loss = evaluate(model, params, x_flat, xte, yte, args.eval_bs)
        cum = time.time() - t0
        for k, v in [("round", t + 1), ("acc", acc), ("loss", loss), ("lr", lr), ("time", time.time() - tr), ("cum_time", cum),
                     ("coherence", diag.get("coherence")), ("cos_align_mean", diag.get("cos_align_mean")),
                     ("idio_ratio_mean", diag.get("idio_ratio_mean")), ("idio_sq_frac", diag.get("idio_sq_frac")),
                     ("mean_sq_norm", diag.get("mean_sq_norm")), ("consensus_sq_norm", diag.get("consensus_sq_norm")),
                     ("gamma", diag.get("gamma")), ("u_persist_mean", diag.get("u_persist_mean")), ("cos_gu", out["cos_gu"]),
                     ("alpha_t", cur_alpha), ("coh_ema", diag.get("coh_ema"))]:
            hist[k].append(v)
        if t % 5 == 0 or t == args.rounds - 1:
            logger.info(f"[{run_id}] round {t + 1:3d}/{args.rounds} | acc {acc:6.2f} | loss {loss:6.3f} | "
                        f"coh {diag.get('coherence', float('nan')):.3f} | idio {diag.get('idio_ratio_mean', float('nan')):.3f} | "
                        f"{cum / (t + 1):.2f}s/round")

        result = {
            "run_id": run_id, "config": vars(args), "partition_stats": pstats, "n_params": dim, "hist": hist,
            "summary": {
                "final_acc": float(np.mean(hist["acc"][-10:])),
                "best_acc": float(np.max(hist["acc"])), "last_acc": float(hist["acc"][-1]),
                "acc_at_50": float(hist["acc"][49]) if len(hist["acc"]) >= 50 else None,
                "acc_at_100": float(hist["acc"][99]) if len(hist["acc"]) >= 100 else None,
                "rounds_done": len(hist["acc"]), "total_time_s": cum,
                "mean_coherence": nanmean(hist["coherence"]), "mean_idio_ratio": nanmean(hist["idio_ratio_mean"]),
                "mean_cos_gu": nanmean(hist["cos_gu"]), "mean_u_persist": nanmean(hist["u_persist_mean"]),
            },
            "env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
                    "python": sys.version.split()[0], "cuda": torch.version.cuda, "git_commit": _git_commit()},
        }
        if (t + 1) % args.ckpt_every == 0 or t == args.rounds - 1:
            with open(out_path, "w") as f:
                json.dump(result, f)
    logger.info(f"[{run_id}] FINISHED | final_acc(last10) {result['summary']['final_acc']:.2f} | best "
                f"{result['summary']['best_acc']:.2f} | last {result['summary']['last_acc']:.2f} | "
                f"time {cum / 60:.1f} min")
    if args.save_model:                          # final global model, used by the landscape / t-SNE figures
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save({"names": names, "flat": x_flat.detach().cpu(), "model": args.model, "n_cls": n_cls,
                    "dataset": args.dataset, "run_id": run_id, "final_acc": result["summary"]["final_acc"],
                    "config": vars(args)}, args.save_model)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       timeout=5).decode().strip()
    except Exception:
        return None


if __name__ == "__main__":
    main()
