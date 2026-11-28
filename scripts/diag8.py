#!/usr/bin/env python3
"""Diagnostics 8: why does a second vmapped grad call (SAM) fail? """
import os
import sys
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from client import flat_to_views, make_loss_fn  # noqa: E402
from models import build_model  # noqa: E402
from utils import flat_list  # noqa: E402

device = "cuda"
for mname in ["cnn", "resnet18gn"]:
    torch.manual_seed(0)
    model = build_model(mname, 10).to(device)
    params = list(model.parameters())
    names = [n for n, _ in model.named_parameters()]
    loss_fn = make_loss_fn(model)
    x_flat = flat_list(params)
    for n_s in [1, 10]:
        theta = {k: v.unsqueeze(0).expand(n_s, *v.shape).clone() for k, v in zip(names, flat_to_views(x_flat, params))}
        theta = {k: v.requires_grad_(False) for k, v in theta.items()}
        xb = torch.randn(n_s, 50, 3, 32, 32, device=device)
        yb = torch.randint(0, 10, (n_s, 50), device=device)
        grad_fn = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(0, 0, 0))
        try:
            g = grad_fn(theta, xb, yb)
            k0 = names[0]
            print(f"{mname} n_s={n_s}: first grad ok; type={type(g[k0]).__name__} req={g[k0].requires_grad} "
                  f"base={g[k0]._base is not None} shape={tuple(g[k0].shape)}", flush=True)
            for variant in ["plain", "detached+cloned", "no_grad"]:
                try:
                    if variant == "plain":
                        at = {k: theta[k] + 0.01 * g[k] for k in names}
                    elif variant == "detached+cloned":
                        at = {k: (theta[k] + 0.01 * g[k]).detach().clone() for k in names}
                    else:
                        with torch.no_grad():
                            at = {k: theta[k] + 0.01 * g[k] for k in names}
                    g2 = grad_fn(at, xb, yb)
                    print(f"   second grad [{variant}] ok, max|g2|={float(g2[k0].abs().max()):.3e}", flush=True)
                except Exception as e:
                    print(f"   second grad [{variant}] FAILED: {str(e)[:120]}", flush=True)
        except Exception as e:
            print(f"{mname} n_s={n_s}: first grad FAILED: {str(e)[:160]}", flush=True)
