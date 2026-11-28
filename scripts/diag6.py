#!/usr/bin/env python3
"""Diagnostics 6: profile of the batched (vmap) step: where does the time go?"""
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from client import make_loss_fn, per_model_norm  # noqa: E402
from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from utils import flat_list, gpu_augment  # noqa: E402

device = "cuda"
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", os.path.join(ROOT, "data"), device)
model = build_model("resnet18gn", n_cls).to(device)
params = list(model.parameters())
names = [n for n, _ in model.named_parameters()]
loss_fn = make_loss_fn(model)
x_flat = flat_list(params).clone()
from client import flat_to_views  # noqa: E402

for n_s in [10]:
    theta = {k: v.unsqueeze(0).expand(n_s, *v.shape).clone().contiguous() for k, v in zip(names, flat_to_views(x_flat, params))}
    xb = xtr[:n_s * 50].view(n_s, 50, *xtr.shape[1:]).contiguous()
    yb = ytr[:n_s * 50].view(n_s, 50).contiguous()

    def full_step():
        g = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(0, 0, 0))(theta, xb, yb)
        with torch.no_grad():
            for k in theta:
                theta[k] = theta[k] - 0.1 * g[k]

    def fwd_only():
        with torch.no_grad():
            torch.func.vmap(lambda p, x: torch.func.functional_call(model, p, (x,)), in_dims=(0, 0))(theta, xb)

    for fn, label in [(fwd_only, "vmap fwd only"), (full_step, "vmap fwd+bwd+update")]:
        for _ in range(3):
            fn()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        print(f"n_s={n_s} {label:22s} {(time.time() - t0) / 20 * 1000:7.1f} ms  (= {(time.time() - t0) / 20 * 1000 / n_s:5.1f} ms per client-step)", flush=True)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            full_step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14))
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))

# eager single-client reference timing for comparison
model_cl = model.to(memory_format=torch.channels_last)
p1 = list(model_cl.parameters())
xb1 = xtr[:50].contiguous(memory_format=torch.channels_last)
torch.cuda.synchronize(); t0 = time.time()
for _ in range(50):
    loss = torch.nn.functional.cross_entropy(model_cl(xb1), ytr[:50])
    g = torch.autograd.grad(loss, p1)
    with torch.no_grad():
        for p, gr in zip(p1, g):
            p.add_(gr, alpha=-0.1)
torch.cuda.synchronize()
print(f"eager single client fp32: {(time.time() - t0) / 50 * 1000:5.1f} ms per client-step")
