#!/usr/bin/env python3
"""Numerical equivalence test: batched (vmap) local solver  ==  sequential reference solver.

For one client, the same mini-batches, the same augmentation randomness and the same
hyper-parameters are fed to both implementations; the resulting local parameters must agree
to floating-point accuracy (TF32 is disabled so that both paths run in strict fp32).
Run on the GPU:  python3 tests/test_equivalence.py [model]     (K=<steps> python3 ... )
"""
import os
import sys
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import client as cb            # noqa: E402  (batched implementation)
import client_seq as cs        # noqa: E402  (sequential reference)
from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from utils import copy_into, flat_list  # noqa: E402

device = "cuda"
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
model_name = sys.argv[1] if len(sys.argv) > 1 else "resnet18gn"
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", os.path.join(ROOT, "data"), device)
model = build_model(model_name, n_cls).to(device)
params = list(model.parameters())
names = [n for n, _ in model.named_parameters()]
loss_fn = cb.make_loss_fn(model)
dim = sum(p.numel() for p in params)

K = int(os.environ.get("K", "6" if model_name == "mlp" else "1"))   # conv models: 1 step (kernel rounding), MLP: 6 steps
BASE = dict(B=50, E=1, local_steps=K, rho=0.0, sam_dir="local", lam=0.5, alpha=0.1, mu=0.1, wd=5e-4,
            kappa=0.0, mom_beta=0.9, no_amp=True, clip=0.0, momentum=0.9, cons_ema=0.0, server_mom=0.0, track_drift=0)
CONFIGS = [
    ("fedavg", dict()),
    ("fedprox", dict()),
    ("scaffold", dict()),
    ("feddyn", dict()),
    ("fedsam", dict(rho=0.05)),
    ("fedasam", dict(rho=0.5, sam_dir="asam")),
    ("mofedsam", dict(rho=0.05, sam_dir="momentum")),
    ("ours", dict(rho=0.05, sam_dir="idio", lam=0.5)),
    ("ours", dict(rho=0.0, kappa=5.0, sam_dir="idio")),
    ("fedsam", dict(rho=0.05, sam_dir="idio", lam=0.5)),
    ("ours", dict(rho=0.1, sam_dir="idio", lam=0.75, kappa=2.0)),
]
n_local = 300 if model_name == "mlp" else 50          # conv models: 1 local step (kernel rounding only); MLP: 6 steps
X, Y = xtr[:n_local], ytr[:n_local]
g_state = torch.randn(dim, device=device) * 0.01          # shared (non-zero) client states
c_state = torch.randn(dim, device=device) * 0.01
c_srv = torch.randn(dim, device=device) * 0.01
u_state = torch.randn(dim, device=device)
u_state = u_state / u_state.norm()
x_flat = flat_list(params).clone()

print(f"model={model_name} K={K}  (tf32 off)")
print(f"{'method':10s} {'settings':45s} {'max|diff|':>11s} {'max|update|':>12s} {'diff/update':>12s}")
ok_all = True
for method, kw in CONFIGS:
    args = SimpleNamespace(method=method, **{**BASE, **kw})
    g = torch.Generator(device=device).manual_seed(123)
    sched = [torch.randint(0, X.shape[0], (args.B,), generator=g, device=device) for _ in range(K)]
    args.local_steps = len(sched)

    # ---------------- sequential reference ----------------
    copy_into(params, cb.flat_to_views(x_flat, params))
    st = cs.ClientState()
    st.g = g_state.clone() if method in ("feddyn", "ours") else None
    st.c = c_state.clone() if method == "scaffold" else None
    st.u = u_state.clone() if (args.sam_dir == "idio") else None
    torch.manual_seed(7); torch.cuda.manual_seed_all(7)       # augmentation randomness
    out_seq = cs.local_update(model, params, X, Y, args, st,
                              ctx={"global": cb.flat_to_views(x_flat, params), "x_flat": x_flat, "c": c_srv,
                                   "lr": 0.1, "dim": dim, "round": 0, "schedule": sched})

    # ---------------- batched implementation ----------------
    theta = {k: v.unsqueeze(0).clone() for k, v in zip(names, cb.flat_to_views(x_flat, params))}
    torch.manual_seed(7); torch.cuda.manual_seed_all(7)
    ctx = {"X_all": X, "Y_all": Y, "sizes": torch.tensor([X.shape[0]], device=device),
           "offsets": torch.tensor([0], device=device), "gen": None, "lr": 0.1, "E": 1,
           "x": dict(zip(names, cb.flat_to_views(x_flat, params))),
           "g": dict(zip(names, cb.flat_rows_to_views(g_state.view(1, -1), params))) if method in ("feddyn", "ours") else None,
           "c_k": dict(zip(names, cb.flat_rows_to_views(c_state.view(1, -1), params))) if method == "scaffold" else None,
           "c": dict(zip(names, cb.flat_to_views(c_srv, params))) if method == "scaffold" else None,
           "u": dict(zip(names, cb.flat_rows_to_views(u_state.view(1, -1), params))) if args.sam_dir == "idio" else None,
           "has_u": torch.ones(1, device=device) if args.sam_dir == "idio" else None, "schedule": sched}
    out_b = cb.local_update(loss_fn, theta, args, ctx)
    theta_b = cb.stack_flat(theta, names)[0]

    if method in ("feddyn", "ours"):
        s_b = torch.cat([out_b["g_new"][k].reshape(-1) for k in names]); s_ref = st.g
    elif method == "scaffold":
        s_b = torch.cat([out_b["c_new"][k].reshape(-1) for k in names]); s_ref = st.c
    else:
        s_b = s_ref = torch.zeros(1, device=device)
    d = float((theta_b - out_seq["theta"]).abs().max())
    upd = float((out_seq["theta"] - x_flat).abs().max()) + 1e-12
    s_ref = s_ref.to(device)
    d_s = float((s_b - s_ref).abs().max()) / (float(s_ref.abs().max()) + upd)   # state diff relative to its own scale
    tol = 1e-5 if model_name == "mlp" else 1e-3      # conv models: single-step kernel rounding only (K=1)
    ok = d / upd < tol and d_s < max(tol, 1e-3)
    ok_all &= ok
    print(f"{method:10s} {str(kw):45s} {d:11.3e} {upd:12.3e} {d / upd:12.2e}  state_rel {d_s:.1e}  {'OK' if ok else 'MISMATCH'}")

print("ALL OK" if ok_all else "SOME MISMATCH")
sys.exit(0 if ok_all else 1)
