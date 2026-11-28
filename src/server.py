"""Server-side aggregation rules (stacked implementation).

Rules are expressed on flat parameter vectors.  Given the current global model x and the local
models {theta_k} of the sampled clients S (k = 1..|S|), with Delta_k = theta_k - x:

  fedavg / fedprox / fedsam / fedasam / mofedsam :  x + eta_g * mean_k Delta_k
  scaffold       : x + eta_g * mean_k Delta_k,     c <- c + (1/m) * sum_k (c_k^old - c_k^new)
  feddyn / ours  : h <- h - alpha/m * sum_k Delta_k,   x + mean_k Delta_k - h/alpha
  fedexp         : x + gamma_t * mean_k Delta_k,
                   gamma_t = max(1, sum_k ||Delta_k||^2 / (2|S| (||mean_k Delta_k||^2 + eps)))

Every round the server also decomposes the updates into a consensus part (their mean) and
idiosyncratic parts d_k = Delta_k - mean_j Delta_j, and records the resulting geometry
(coherence, alignment, idiosyncratic ratio).  When the local perturbation is steered, the
normalised idiosyncratic direction u_k is stored and handed back to client k at its next
participation.
"""
import torch


class ServerState:
    def __init__(self, dim: int, device: str):
        self.h = torch.zeros(dim, device=device)    # (kept for reference) FedDyn gradient state
        self.H = torch.zeros(dim, device=device)    # FedDyn: accumulated consensus correction  sum_t (n_t/m) * mean_k Delta_k
        self.c = torch.zeros(dim, device=device)    # SCAFFOLD: mean control variate
        self.v = torch.zeros(dim, device=device)    # server momentum buffer (FedAvgM)
        self.m = torch.zeros(dim, device=device)    # EMA of the consensus update (consensus reference)
        self.coh = None                             # EMA of the coherence (adaptive regularisation)
        self.cons_ref = torch.zeros(dim, device=device)   # consensus direction fed back for consensus-anchoring ("sid")
        self.n_rounds = 0
        self.buf = []                                     # GHBM: FIFO of the last (tau+1) global models


@torch.no_grad()
def server_update(method: str, x_flat: torch.Tensor, deltas: torch.Tensor, args, srv: ServerState,
                  states: dict, idx):
    """deltas: [n_s, dim];  states: {'dc': [n_s, dim] or None, 'U': [M, dim] or None, 'has': [M] bool}."""
    m, n_s = args.n_clients, deltas.shape[0]
    mean_d = deltas.mean(0)
    # running (EMA) consensus direction: a lower-noise reference than the per-round mean update
    if args.cons_ema > 0:
        srv.m = args.cons_ema * srv.m + (1 - args.cons_ema) * mean_d
    else:
        srv.m = mean_d.clone()
    consensus_ref = srv.m if args.cons_ema > 0 else mean_d
    srv.cons_ref = consensus_ref.clone()                          # made available to the clients of the next round
    sq_norms = (deltas.float() ** 2).sum(1)                       # ||Delta_k||^2
    mean_sq = float(sq_norms.mean())
    mean_sq_norm = float(torch.dot(mean_d.float(), mean_d.float()))
    # ---- update geometry: consensus / idiosyncratic decomposition ------------------------
    diag = {
        "mean_sq_norm": mean_sq,
        "mean_norm": float(sq_norms.sqrt().mean()),
        "consensus_sq_norm": mean_sq_norm,
        "coherence": (mean_sq_norm / mean_sq) if mean_sq > 0 else float("nan"),   # ||mean||^2 / mean ||.||^2
    }
    if mean_sq_norm > 0 and mean_sq > 0:
        dots = deltas.float() @ mean_d.float()
        cos = dots / (sq_norms.sqrt() * mean_sq_norm ** 0.5 + 1e-12)
        idio_sq = (sq_norms - 2 * dots + mean_sq_norm).clamp_min(0)                 # ||d_k||^2
        diag["cos_align_mean"] = float(cos.mean())
        diag["idio_ratio_mean"] = float((idio_sq.sqrt() / (sq_norms.sqrt() + 1e-12)).mean())
        diag["idio_sq_frac"] = float(idio_sq.sum() / (sq_norms.sum() + 1e-12))
    else:
        diag["cos_align_mean"] = diag["idio_ratio_mean"] = diag["idio_sq_frac"] = float("nan")

    # ---- aggregation ------------------------------------------------------------------------
    # FedDyn's server step x <- x + mean_k Delta_k - h/alpha with h <- h - alpha/m sum_k Delta_k is written here in
    # the alpha-free form H <- H + (n/m) * mean_k Delta_k ;  x <- x + mean_k Delta_k + H  (identical for constant alpha)
    if method in ("fedavg", "fedprox", "fedsam", "fedasam", "mofedsam", "fedehd"):
        if args.server_mom > 0:                                     # server momentum (FedAvgM)
            srv.v = args.server_mom * srv.v + mean_d
            new_x = x_flat + args.server_lr * srv.v
        else:
            new_x = x_flat + args.server_lr * mean_d
    elif method == "scaffold":
        new_x = x_flat + args.server_lr * mean_d
        srv.c = srv.c + torch.cat([d.sum(0).reshape(-1) for d in states["dc"].values()]) / m   # c <- c + (1/m) sum_k y_k
    elif method in ("feddyn", "ours"):
        srv.H = srv.H + (n_s / m) * mean_d
        new_x = x_flat + mean_d + srv.H
    elif method == "sid":
        # decomposition-native: the client anchors its local motion to the consensus direction, so the
        # server simply averages (no accumulated gradient state, no H)
        new_x = x_flat + args.server_lr * mean_d
    elif method == "feddc":
        # FedDC: h_i^+ = h_i - alpha (theta_i - x);  w^{t+1} = mean_i(theta_i + h_i^+) = x + (1-alpha) mean_d + mean_i h_i
        HD = states["HD"]
        mean_h = torch.stack([HD[i] for i in idx]).mean(0)   # mean of the OLD per-client drift
        new_x = x_flat + (1.0 - args.alpha) * mean_d + mean_h
        for r, i in enumerate(idx):
            HD[i] = HD[i] - args.alpha * deltas[r]           # h_i^+ = h_i - alpha (theta_i - x)
    elif method == "ghbm":
        # GHBM (stateless, server momentum): x <- x + eta_g mean_d + (beta/tau) (x - x_{t-tau-1})
        if len(srv.buf) >= args.ghbm_tau + 1:
            mom = (args.ghbm_beta / args.ghbm_tau) * (x_flat - srv.buf[0])
        else:
            mom = 0.0
        new_x = x_flat + args.server_lr * mean_d + mom
        srv.buf.append(x_flat.clone())
        if len(srv.buf) > args.ghbm_tau + 1:
            srv.buf.pop(0)
    elif method == "fedexp":
        gamma = max(1.0, float(sq_norms.sum()) / (2.0 * n_s * (mean_sq_norm + args.exp_eps)))
        diag["gamma"] = gamma
        new_x = x_flat + gamma * mean_d
    else:
        raise ValueError(method)

    # ---- coherence-adaptive regularisation strength (used by the clients of the NEXT round) ----
    alpha_t = args.alpha
    if getattr(args, "alpha_adapt", 0):
        coh = diag["coherence"]
        srv.coh = coh if srv.coh is None else args.coh_ema * srv.coh + (1 - args.coh_ema) * coh
        frac = (srv.coh - args.kappa_lo) / (args.kappa_hi - args.kappa_lo)
        alpha_t = float(min(max(args.alpha_min + (args.alpha_max - args.alpha_min) * frac, args.alpha_min), args.alpha_max))
        diag["alpha_t"] = alpha_t
        diag["coh_ema"] = float(srv.coh)

    # ---- drift directions --------------------------------------------------------------------
    if args.sam_dir in ("idio", "consensus") or args.track_drift:
        U, has = states["U"], states["has"]
        R = states.get("R")
        persist = []
        for r in range(n_s):
            i = int(idx[r])
            d = deltas[r] - consensus_ref                            # idiosyncratic component of the update
            if args.sam_dir == "consensus":
                u = consensus_ref / (float(consensus_ref.norm()) + 1e-12)
                ratio = 1.0
            elif args.sign_quant:
                u = -torch.sign(d) / (d.numel() ** 0.5)               # 1 bit per coordinate, still a unit vector
                ratio = float((d.norm() / (deltas[r].norm() + 1e-12)).clamp(0, 1))
            else:
                # a client's update points opposite to its (idiosyncratic) gradient; the sharpness-aware
                # perturbation is an ascent step, so the stored direction is the NEGATIVE update direction
                u = -d / (d.norm() + 1e-12)
                ratio = float((d.norm() / (deltas[r].norm() + 1e-12)).clamp(0, 1))
            if R is not None:
                R[i] = ratio
            if bool(has[i]):
                persist.append(float(torch.dot(u, U[i])))
                if args.idio_ema > 0:
                    blend = args.idio_ema * U[i] + (1 - args.idio_ema) * u
                    u = blend / (blend.norm() + 1e-12)
            U[i] = u
            has[i] = True
        if persist:
            diag["u_persist_mean"] = sum(persist) / len(persist)
    srv.n_rounds += 1
    return new_x, diag
