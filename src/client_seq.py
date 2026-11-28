"""Client-side local solvers.

`local_update` runs E epochs of local SGD for one client and adds the method-specific
correction terms to the stochastic gradient:

  fedavg / fedexp          : L_k(theta)
  fedprox                  : L_k(theta) + mu/2 * ||theta - x||^2
  scaffold                 : L_k(theta) with control variate (c_k - c)
  feddyn                   : L_k(theta) - <g_k, theta> + alpha/2 * ||theta - x||^2
  fedsam / fedasam / mofedsam : sharpness-aware minimisation of L_k (local perturbation)
  ours                     : FedDyn objective + drift-steered SAM perturbation
                             (+ optional anisotropic penalty along the drift direction)

Sharpness-aware step (Foret et al., 2021):    theta <- theta - eta * grad L(theta + eps),  |eps| <= rho.
The *direction* of eps is what distinguishes the SAM variants:
  'local'     : eps || grad L(theta)                               (FedSAM)
  'asam'      : eps || |theta| * grad L(theta)  (element-wise adaptive, FedASAM)
  'momentum'  : eps || EMA of gradients                             (MoFedSAM)
  'idio' / 'consensus' : (1-lam) * local gradient  +  lam * server-side direction u_k
"""
import math

import torch
import torch.nn.functional as F

from utils import clone_list, flat_list, gpu_augment, list_dot, list_norm


class ClientState:
    """Persistent per-client state (kept on CPU, moved to the GPU only when the client is active)."""

    def __init__(self):
        self.g = None          # FedDyn gradient state  grad L_k(theta_k^{prev})   (flat vector)
        self.c = None          # SCAFFOLD control variate c_k                       (flat vector)
        self.u = None          # server-estimated drift direction (unit vector)     (flat vector)
        self.last_round = -1   # last round in which the client participated
        self.n_part = 0        # number of participations


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def flat_to_views(vec: torch.Tensor, params):
    """Split a flat vector into views matching the shapes of `params` (no copy)."""
    out, off = [], 0
    for p in params:
        n = p.numel()
        out.append(vec[off:off + n].view_as(p))
        off += n
    return out


@torch.no_grad()
def local_loss(model, x, y, bs: int = 512) -> float:
    """Mean cross-entropy of `model` on (x, y) - used by FedExP for its local progress report."""
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, x.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x[s:s + bs].contiguous(memory_format=torch.channels_last))
        tot += F.cross_entropy(out.float(), y[s:s + bs], reduction="sum").item()
        n += y[s:s + bs].numel()
    if was_training:
        model.train()
    return tot / max(n, 1)


def _direction(g, params, args, st, mom):
    """Return the (unnormalised) perturbation direction for the SAM step."""
    mode = args.sam_dir
    if mode == "asam":
        # ASAM: eps = rho * T^2 g / ||T g|| with T = diag(|theta|)^(1/2)
        t = [torch.sqrt(p.detach().abs() + 1e-6) for p in params]
        num = [(gi * ti * ti) for gi, ti in zip(g, t)]
        den = torch.sqrt(sum(torch.sum((gi * ti) ** 2) for gi, ti in zip(g, t)))
        return num, den
    if mode == "momentum":
        beta = args.mom_beta
        if mom["m"] is None:
            mom["m"] = [(1 - beta) * gi for gi in g]
        else:
            mom["m"] = [beta * mi + (1 - beta) * gi for mi, gi in zip(mom["m"], g)]
        return mom["m"], list_norm(mom["m"])
    # 'local' | 'idio' | 'consensus'
    gn = list_norm(g)
    ghat = [gi / (gn + 1e-12) for gi in g]
    if mode in ("idio", "consensus") and st.u is not None:
        u = flat_to_views(st.u, params)
        lam = args.lam
        direction = [(1 - lam) * gi + lam * ui for gi, ui in zip(ghat, u)]
        return direction, list_norm(direction)
    return ghat, torch.tensor(1.0, device=g[0].device)


# --------------------------------------------------------------------------- #
# local solver
# --------------------------------------------------------------------------- #
def local_update(model, params, x, y, args, st: ClientState, ctx: dict) -> dict:
    """Run the local training of one client.

    Returns a dict with the local parameters (flat), the number of local steps K, the local
    loss before/after (for FedExP) and the SCAFFOLD control-variate change.
    """
    device = x.device
    method = args.method
    lr = ctx["lr"]
    g_global = ctx["global"]                      # views of the global model (no grad)
    n = x.shape[0]
    bs = args.B
    # Every mini-batch has exactly `bs` samples (the remainder of an epoch is dropped; a tiny
    # client with fewer than `bs` samples is re-sampled to `bs`).  Keeping a single batch shape
    # lets cuDNN reuse its algorithm selection across clients and rounds.
    steps_per_epoch = max(1, n // bs)
    K = steps_per_epoch * args.E

    # (FedExP uses the norm of the local updates only; no local function values are needed.)
    loss_before = loss_after = float("nan")

    # ---- move client states to the device ------------------------------------
    gk = st.g.to(device, non_blocking=True) if (st.g is not None and method in ("feddyn", "ours")) else None
    ck = st.c.to(device, non_blocking=True) if (st.c is not None and method == "scaffold") else None
    c_srv = ctx["c"] if method == "scaffold" else None          # flat server CV
    use_u = (args.sam_dir in ("idio", "consensus") and (args.rho > 0 or args.kappa > 0) and st.u is not None)
    u_views = flat_to_views(st.u.to(device, non_blocking=True), params) if use_u else None

    if gk is None and method in ("feddyn", "ours"):
        gk = torch.zeros(ctx["dim"], device=device)
    if ck is None and method == "scaffold":
        ck = torch.zeros(ctx["dim"], device=device)
    gk_views = flat_to_views(gk, params) if method in ("feddyn", "ours") else None
    ck_views = flat_to_views(ck, params) if method == "scaffold" else None
    c_views = flat_to_views(c_srv, params) if method == "scaffold" else None

    mom = {"m": None}
    vel = [torch.zeros_like(p) for p in params] if getattr(args, "momentum", 0.0) > 0 else None
    diag_cos = []   # cosine between the local gradient and the server-side drift direction

    model.train()
    amp_on = not getattr(args, "no_amp", False)
    schedule = ctx.get("schedule")          # optional pre-computed batches (used by the equivalence test)
    for _ in range(args.E):
      if schedule is not None:
        batches = [schedule[_ * steps_per_epoch + s] if _ * steps_per_epoch + s < len(schedule) else None
                   for s in range(steps_per_epoch)]
        batches = [b for b in batches if b is not None]
      else:
        perm = torch.randperm(n, device=device)
        batches = [perm[s * bs:(s + 1) * bs] for s in range(steps_per_epoch)]
      for idx in batches:
            if idx.numel() < bs:                                   # tiny client: pad by re-sampling
                idx = idx[torch.randint(0, idx.numel(), (bs,), device=device)]
            xb = gpu_augment(x[idx]).contiguous(memory_format=torch.channels_last)
            yb = y[idx]

            # ---- gradient at theta -------------------------------------------------
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                loss = F.cross_entropy(model(xb), yb)
            g = torch.autograd.grad(loss, params)

            eps = None
            if args.rho > 0:
                direction, dn = _direction(g, params, args, st, mom)
                if args.sam_dir in ("idio", "consensus") and st.u is not None and method == "ours":
                    diag_cos.append(float(list_dot([gi.float() for gi in g], u_views) / (list_norm(g) + 1e-12)))
                scale = args.rho / (dn + 1e-12)
                eps = [scale * d.float() for d in direction]
                with torch.no_grad():
                    for p, e in zip(params, eps):
                        p.add_(e)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                    loss2 = F.cross_entropy(model(xb), yb)
                g = torch.autograd.grad(loss2, params)
                with torch.no_grad():
                    for p, e in zip(params, eps):
                        p.sub_(e)

            # ---- correction terms evaluated at theta + eps ---------------------------
            reg = None
            if method in ("feddyn", "ours"):
                at = [(p.detach() + e) for p, e in zip(params, eps)] if eps is not None else [p.detach() for p in params]
                reg = [args.alpha * (a - xx) - gkj for a, xx, gkj in zip(at, g_global, gk_views)]
                if args.kappa > 0 and u_views is not None:
                    s_aniso = sum(torch.dot((a - xx).reshape(-1).float(), ui.reshape(-1).float())
                                  for a, xx, ui in zip(at, g_global, u_views))
                    reg = [r + args.kappa * s_aniso * ui for r, ui in zip(reg, u_views)]
            elif method == "fedprox":
                at = [(p.detach() + e) for p, e in zip(params, eps)] if eps is not None else [p.detach() for p in params]
                reg = [args.mu * (a - xx) for a, xx in zip(at, g_global)]
            elif method == "scaffold":
                reg = [cj - ckj for cj, ckj in zip(c_views, ck_views)]

            # ---- SGD step ---------------------------------------------------------------
            with torch.no_grad():
                grads = []
                for j, p in enumerate(params):
                    gr = g[j].float()
                    if reg is not None:
                        gr = gr + reg[j]
                    if args.wd > 0:
                        gr = gr + args.wd * p
                    grads.append(gr)
                if args.clip > 0:
                    tot = torch.sqrt(sum(torch.sum(gr.float() ** 2) for gr in grads))
                    if tot > args.clip:
                        grads = [gr * (args.clip / tot) for gr in grads]
                for j, (p, gr) in enumerate(zip(params, grads)):
                    if getattr(args, "momentum", 0.0) > 0:
                        vel[j] = args.momentum * vel[j] + gr
                        p.add_(vel[j], alpha=-lr)
                    else:
                        p.add_(gr, alpha=-lr)

    theta = flat_list(params).clone()

    # ---- bookkeeping of client states -----------------------------------------
    dc = None
    if method in ("feddyn", "ours"):
        # grad L_k(theta_k^t) = grad L_k(theta_k^{t-1}) - alpha (theta_k^t - x)     (FedDyn, Eq. 2)
        st.g = (gk - args.alpha * (theta - ctx["x_flat"])).cpu()
    if method == "scaffold":
        c_old = ck.clone()
        c_new = ck - c_srv + (ctx["x_flat"] - theta) / (K * lr)          # option II
        dc = (c_new - c_old).clone()
        st.c = c_new.cpu()
    st.last_round = ctx["round"]
    st.n_part += 1

    return {
        "theta": theta, "K": K, "loss_before": loss_before, "loss_after": loss_after, "dc": dc,
        "cos_gu": (sum(diag_cos) / len(diag_cos)) if diag_cos else float("nan"),
        "n_steps_grad": len(diag_cos),
    }
