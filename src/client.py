"""Client-side local solvers - batched implementation.

All sampled clients of a round are trained *simultaneously*: their parameters are stacked
along a leading client dimension and ``torch.func.vmap`` evaluates the forward / backward
pass of every client inside one set of kernels.  Mathematically each client runs exactly
the local solver described in the paper (the clients never interact during local training);
``tests/test_equivalence.py`` checks this numerically against the sequential reference
implementation in ``client_seq.py``.

Local objective (theta = local parameters, x = received global model):

  fedavg / fedexp          : L_k(theta)
  fedprox                  : L_k(theta) + mu/2 ||theta - x||^2
  scaffold                 : L_k(theta) with control variate (c - c_k)
  feddyn                   : L_k(theta) - <g_k, theta> + alpha/2 ||theta - x||^2
  fedsam / fedasam / mofedsam : sharpness-aware minimisation of L_k (local perturbation)
  ours                     : FedDyn objective + drift-steered SAM perturbation
                             (+ optional anisotropic penalty along the drift direction)

Sharpness-aware step (Foret et al., 2021):  theta <- theta - eta * grad L(theta + eps),  |eps| <= rho.
Perturbation directions:
  'local'     : eps || grad L(theta)                                  (FedSAM)
  'asam'      : eps || |theta| * grad L(theta)                        (FedASAM / ASAM)
  'momentum'  : eps || EMA of the gradients                           (MoFedSAM)
  'idio' / 'consensus' : (1-lam) * normalised local gradient + lam * server-side direction u_k

All per-parameter arithmetic uses fused ``torch._foreach_*`` kernels so that one local step
issues a handful of kernel launches instead of hundreds.
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from utils import gpu_augment


# --------------------------------------------------------------------------- #
# helpers for "stacked" parameter lists:  name -> tensor of shape [n_s, *param_shape]
# --------------------------------------------------------------------------- #
def flat_rows(ts) -> torch.Tensor:
    """Concatenate a list of [n_s, ...] tensors into one [n_s, dim] tensor."""
    return torch.cat([t.reshape(t.shape[0], -1) for t in ts], dim=1)


def per_model_norm(ts) -> torch.Tensor:
    """L2 norm of every client's full parameter vector -> [n_s]."""
    return torch.linalg.vector_norm(flat_rows(ts), dim=1)


def per_model_dot(a, b) -> torch.Tensor:
    """Inner product of every client's parameter vectors -> [n_s]."""
    return (flat_rows(a) * flat_rows(b)).sum(1)


def lead(v: torch.Tensor, ts):
    """Reshape a [n_s] vector for broadcasting against each stacked parameter of `ts`."""
    return [v.reshape(v.shape[0], *([1] * (t.dim() - 1))) for t in ts]


def make_loss_fn(model):
    """Functional loss: params -> mean cross-entropy of model(params) on a batch."""

    def loss_fn(params, x, y):
        out = functional_call(model, params, (x,))
        return F.cross_entropy(out, y)

    return loss_fn


def flat_to_views(vec: torch.Tensor, params):
    """Split a flat vector into views matching the shapes of `params` (no copy)."""
    out, off = [], 0
    for p in params:
        n = p.numel()
        out.append(vec[off:off + n].view_as(p))
        off += n
    return out


def flat_rows_to_views(rows: torch.Tensor, params):
    """Split rows [n_s, dim] into views shaped [n_s, *p.shape] (one per parameter)."""
    out, off = [], 0
    for p in params:
        n = p.numel()
        out.append(rows[:, off:off + n].view(rows.shape[0], *p.shape))
        off += n
    return out


def stack_flat(theta: dict, names) -> torch.Tensor:
    """Concatenate a stacked parameter dict into [n_s, dim]."""
    return flat_rows([theta[k] for k in names])


def _perturbation_direction(G, P, args, U, lam_eff, mom):
    """Unnormalised SAM perturbation direction (list) and its per-client norm."""
    mode = args.sam_dir
    fa, fm, fs = torch._foreach_add, torch._foreach_mul, torch._foreach_sub
    if mode == "asam":
        t = torch._foreach_sqrt(torch._foreach_add(torch._foreach_abs(P), 1e-6))   # T = diag(|theta|)^(1/2)
        return fm(fm(G, t), t), per_model_norm(fm(G, t))
    if mode == "momentum":
        beta = args.mom_beta
        if mom["m"] is None:
            mom["m"] = fm(G, 1 - beta)
        else:
            mom["m"] = fa(fm(mom["m"], beta), fm(G, 1 - beta))
        return mom["m"], per_model_norm(mom["m"])
    # 'local' | 'idio' | 'consensus'
    gn = per_model_norm(G)
    ghat = fm(G, lead(1.0 / (gn + 1e-12), G))
    if U is None:
        return ghat, torch.ones_like(gn)
    lam = lead(lam_eff, G)
    direction = fa(fm(ghat, [1 - l for l in lam]), fm(U, lam))
    return direction, per_model_norm(direction)


# --------------------------------------------------------------------------- #
# local solver for all sampled clients of one round
# --------------------------------------------------------------------------- #
def local_update(loss_fn, theta: dict, args, ctx: dict) -> dict:
    """Run the local epochs of all sampled clients (in parallel).

    theta : dict name -> [n_s, *shape], initialised with the global model, updated in place
    ctx   : X_all/Y_all (client data stored back to back), sizes/offsets (per client), E (local epochs),
            gen (CUDA generator), lr, x (global model dict), alpha (regularisation strength),
            g / c_k / c (client states), u (stacked drift directions, zero rows for clients without one),
            has_u
    returns dict with the new client states (g_new for FedDyn, c_new / dc for SCAFFOLD)
    and the mean cosine between the local gradient and the drift direction.
    """
    device = ctx["X_all"].device
    names = list(theta.keys())
    n_s = theta[names[0]].shape[0]
    B, E, lr = args.B, ctx["E"], ctx["lr"]
    alpha_t = ctx.get("alpha", args.alpha)          # regularisation strength (possibly adapted by the server)
    # local epochs -> per-client step counts  K_k = E * max(1, floor(n_k / B));  all clients are advanced
    # together for K = max_k K_k steps and clients that have already finished are frozen (lr multiplier 0)
    sizes_all = ctx["sizes"]
    Ks = E * torch.clamp(sizes_all // B, min=1)
    K = int(Ks.max())
    method = args.method
    grad_fn = vmap(grad(loss_fn), in_dims=(0, 0, 0))
    x = ctx["x"]
    X = [x[k] for k in names]
    g_s = ctx["g"] if method in ("feddyn", "ours") else None
    GS = [g_s[k] for k in names] if g_s is not None else None
    c_k = ctx["c_k"] if method == "scaffold" else None
    CK = [c_k[k] for k in names] if c_k is not None else None
    c = ctx["c"] if method == "scaffold" else None
    C = [c[k] for k in names] if c is not None else None
    hdc = ctx["hdc"] if method == "feddc" else None
    HD = [hdc[k] for k in names] if hdc is not None else None
    use_u = args.sam_dir in ("idio", "consensus") and (args.rho > 0 or args.kappa > 0)
    u = ctx["u"] if use_u else None
    U = [u[k] for k in names] if u is not None else None
    lam_eff = args.lam * ctx["has_u"] if use_u else None        # lam for clients that hold a direction, 0 otherwise
    if use_u and getattr(args, "drift_prop", 0) and ctx.get("r") is not None:
        lam_eff = lam_eff * ctx["r"].clamp(0, 1)               # drift-proportional steering: steer where drift dominates
    sizes, offsets = ctx["sizes"], ctx["offsets"]
    mom = {"m": None}
    vel = [torch.zeros_like(theta[k]) for k in names] if args.momentum > 0 else None
    fa, fm, fs = torch._foreach_add, torch._foreach_mul, torch._foreach_sub
    cos_sum, cos_n = 0.0, 0

    for step in range(K):
        # ---- mini-batches: B indices drawn uniformly at random from every client's data ----
        if ctx.get("schedule") is not None:                       # pre-computed batches (used by the tests)
            flat = ctx["schedule"][step]
        else:
            pos = ((torch.rand(n_s, B, generator=ctx["gen"], device=device) * sizes[:, None]).long()) % sizes[:, None]
            flat = (offsets[:n_s, None] + pos).reshape(-1)
        xb = gpu_augment(ctx["X_all"][flat], flip=ctx.get("aug_flip", True))
        xb = xb.view(n_s, B, *xb.shape[1:])
        yb = ctx["Y_all"][flat].view(n_s, B)

        # ---- gradient at theta (all clients in one shot) --------------------------------
        gd = grad_fn(theta, xb, yb)
        G = [gd[k] for k in names]
        P = [theta[k] for k in names]
        if U is not None and args.sam_dir == "idio" and step % 10 == 0:
            cos_sum += float(((per_model_dot(G, U) / (per_model_norm(G) + 1e-12)) * ctx["has_u"]).sum())
            cos_n += int(ctx["has_u"].sum())
        eps, AT = None, P
        if args.rho > 0:
            direction, dn = _perturbation_direction(G, P, args, U, lam_eff, mom)
            scale = args.rho / (dn + 1e-12)                                 # [n_s]
            eps = fm(direction, lead(scale, direction))
            AT = fa(P, eps)
            gd = grad_fn(dict(zip(names, AT)), xb, yb)
            G = [gd[k] for k in names]
        aniso = None
        if args.kappa > 0 and U is not None:
            # anisotropic penalty  kappa/2 * <u_k, theta - x>^2  along the client's drift direction
            aniso = per_model_dot(U, fs(AT, X)) * ctx["has_u"]             # [n_s]

        # ---- parameter update -----------------------------------------------------------
        with torch.no_grad():
            active = lr * (Ks > step).float()                # clients that finished their local epochs are frozen
            gr = fm(G, 1.0)
            if method in ("feddyn", "ours"):
                gr = fa(gr, fs(fm(fs(AT, X), alpha_t), GS))          # g + alpha (theta' - x) - g_k
            elif method == "sid":
                # consensus-anchoring (decomposition-native): penalise the part of the local move that is
                # orthogonal to the consensus direction Delta-bar; no per-client gradient state is needed
                diff = fs(AT, X)                                     # list of [n_s, *shape]
                cn2 = float(ctx["cons_norm2"])
                if cn2 > 1e-12:
                    s = (flat_rows(diff) @ ctx["cons_flat"]) / cn2   # per-client projection coefficient [n_s]
                    cons_rows = flat_rows_to_views(s[:, None] * ctx["cons_flat"][None, :], X)
                    gr = fa(gr, fm(fs(diff, cons_rows), alpha_t))    # g + alpha (diff - s * Delta-bar)
            elif method == "feddc":
                gr = fa(gr, fm(fa(fs(AT, X), HD), alpha_t))     # g + alpha (theta' - x + h_i)
            elif method == "fedprox":
                gr = fa(gr, fm(fs(AT, X), args.mu))                   # g + mu (theta' - x)
            elif method == "fedehd":
                # FedEHD (fixed coefficients): (1+lambda_2) g + lambda_H sign(g) + lambda_3 g|g|
                gr = fm(G, 1.0 + args.ehd_c2)
                gr = fa(gr, fm([g.sign() for g in G], args.ehd_ch))
                gr = fa(gr, fm(fm(G, [g.abs() for g in G]), args.ehd_c3))
            elif method == "scaffold":
                gr = fa(gr, fs(C, CK))                                # g + c - c_k
            if aniso is not None:
                gr = fa(gr, fm(U, lead(args.kappa * aniso, U)))      # + kappa <u, theta'-x> u
            if args.wd > 0:
                gr = fa(gr, fm(P, args.wd))
            if args.momentum > 0:                                     # local momentum, re-initialised every round
                vel = fa(fm(vel, args.momentum), gr)
                upd = fm(vel, lead(active, vel))
            else:
                upd = fm(gr, lead(active, gr))
            theta.update(dict(zip(names, fs(P, upd))))

    out = {"cos_gu": (cos_sum / cos_n) if cos_n else float("nan")}
    T = [theta[k] for k in names]
    if method in ("feddyn", "ours"):
        # grad L_k(theta_k^t) = grad L_k(theta_k^{t-1}) - alpha (theta_k^t - x)      (FedDyn, Eq. 2)
        out["g_new"] = dict(zip(names, fs(GS, fm(fs(T, X), alpha_t))))
    if method == "scaffold":
        inv = 1.0 / (Ks * lr)
        c_new = fa(fs(CK, C), fm(fs(X, T), lead(inv, T)))               # option II
        out["c_new"] = dict(zip(names, c_new))
        out["dc"] = dict(zip(names, fs(c_new, CK)))                      # change of the control variate
    return out
