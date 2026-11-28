"""Server-side aggregation rules.

All rules are expressed on flat parameter vectors.  Given the current global model x and the
local models {theta_k} of the sampled clients S, they return the new global model:

  fedavg / fedprox / fedsam / fedasam / mofedsam :  x + eta_g * mean_k(theta_k - x)
  scaffold       : x + mean_k(theta_k - x),  c <- c + (1/m) * sum_k (c_k^old - c_k^new)
  feddyn / ours  : h <- h - alpha/m * sum_k(theta_k - x),   x + mean_k(theta_k - x) - h/alpha
  fedexp         : x + gamma_t * mean_k(theta_k - x),
                   gamma_t = max(1, sum_k ||theta_k - x||^2 / (2|S| (||mean_k(theta_k - x)||^2 + eps)))

In addition the server decomposes every client update into a consensus part (the mean update)
and an idiosyncratic part  d_k = Delta_k - mean_k Delta_k.  For `ours` the normalised
idiosyncratic direction u_k is stored and sent back to client k when it participates again.
"""
import torch


class ServerState:
    def __init__(self, dim: int, device: str):
        self.h = torch.zeros(dim, device=device)    # FedDyn: running gradient state
        self.c = torch.zeros(dim, device=device)    # SCAFFOLD: mean control variate
        self.n_rounds = 0


@torch.no_grad()
def server_update(method: str, x_flat: torch.Tensor, thetas, args, srv: ServerState, states, sampled):
    m, n_s = args.n_clients, len(thetas)
    deltas = [th - x_flat for th in thetas]
    stack = torch.stack(deltas)                                   # [n_s, dim]
    mean_d = stack.mean(0)
    sq_norms = (stack.float() ** 2).sum(1)                        # ||Delta_k||^2
    mean_sq = float(sq_norms.mean())
    mean_sq_norm = float(torch.dot(mean_d.float(), mean_d.float()))
    # ---- update-geometry diagnostics (consensus / idiosyncratic decomposition) ----
    diag = {
        "mean_sq_norm": mean_sq,
        "mean_norm": float(sq_norms.sqrt().mean()),
        "consensus_sq_norm": mean_sq_norm,
        "coherence": (mean_sq_norm / mean_sq) if mean_sq > 0 else float("nan"),     # ||mean||^2 / mean ||.||^2
    }
    if mean_sq_norm > 0 and mean_sq > 0:
        dots = (stack.float() @ mean_d.float())
        cos = dots / (sq_norms.sqrt() * mean_sq_norm ** 0.5 + 1e-12)
        diag["cos_align_mean"] = float(cos.mean())
        idio_sq = (sq_norms - 2 * dots + mean_sq_norm).clamp_min(0)                 # ||d_k||^2
        diag["idio_ratio_mean"] = float((idio_sq.sqrt() / (sq_norms.sqrt() + 1e-12)).mean())
        diag["idio_sq_frac"] = float((idio_sq.sum() / (sq_norms.sum() + 1e-12)))
    else:
        diag["cos_align_mean"] = float("nan")
        diag["idio_ratio_mean"] = float("nan")
        diag["idio_sq_frac"] = float("nan")

    # ---- aggregation ---------------------------------------------------------------
    if method in ("fedavg", "fedprox", "fedsam", "fedasam", "mofedsam"):
        new_x = x_flat + args.server_lr * mean_d
    elif method == "scaffold":
        new_x = x_flat + args.server_lr * mean_d
        srv.c = srv.c + sum(states[i].dc for i in sampled) / m                       # c <- c + (1/m) sum y_i
    elif method in ("feddyn", "ours"):
        srv.h = srv.h - args.alpha * stack.sum(0) / m                               # h <- h - alpha/m sum Delta_k
        new_x = x_flat + mean_d - srv.h / args.alpha                                # x <- mean(theta_k) - h/alpha
    elif method == "fedexp":
        gamma = max(1.0, float(sq_norms.sum()) / (2.0 * n_s * (mean_sq_norm + args.exp_eps)))
        diag["gamma"] = gamma
        new_x = x_flat + gamma * mean_d
    else:
        raise ValueError(method)

    # ---- drift directions (whenever the perturbation is steered; optionally tracked for diagnostics) ----
    if args.sam_dir in ("idio", "consensus") or args.track_drift:
        persist = []
        for row, i in zip(stack, sampled):
            d = row - mean_d                                     # idiosyncratic component of the update
            if args.sam_dir == "consensus":
                u = mean_d / (mean_sq_norm ** 0.5 + 1e-12)
            elif args.sign_quant:
                u = torch.sign(d) / (d.numel() ** 0.5)            # 1 bit per coordinate, still a unit vector
            else:
                u = d / (d.norm() + 1e-12)
            if st.u is not None:
                persist.append(float(torch.dot(u.cpu(), st.u)))
                if args.idio_ema > 0:
                    blend = args.idio_ema * st.u + (1 - args.idio_ema) * u.cpu()
                    st.u = blend / (blend.norm() + 1e-12)
                    u = st.u.to(u.device)
            st.u = u.cpu()
        if persist:
            diag["u_persist_mean"] = sum(persist) / len(persist)
    srv.n_rounds += 1
    return new_x, diag
