#!/usr/bin/env python3
"""Diagnostics 7: speed of the batched (vmap) step for different memory formats / precisions.
A custom GroupNorm module that always computes in fp32 emulates autocast under vmap."""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_dataset  # noqa: E402
from models import ResNetGN  # noqa: E402
from utils import flat_list  # noqa: E402

device = "cuda"
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", os.path.join(ROOT, "data"), device)


class GN32(nn.Module):
    """GroupNorm evaluated in fp32 regardless of the input dtype (like autocast)."""

    def __init__(self, groups, ch):
        super().__init__()
        self.gn = nn.GroupNorm(groups, ch)

    def forward(self, x):
        return self.gn(x.float()).to(x.dtype)


def make_model():
    m = ResNetGN(n_cls)
    for name, mod in m.named_modules():
        if isinstance(mod, nn.GroupNorm):
            parent = m.get_submodule(".".join(name.split(".")[:-1])) if "." in name else m
            setattr(parent, name.split(".")[-1], GN32(mod.num_groups, mod.num_channels))
    return m.to(device)


def loss_fn(params, x, y):
    out = torch.func.functional_call(model, params, (x,))
    return F.cross_entropy(out.float(), y)


model = make_model()
params = list(model.parameters())
names = [n for n, _ in model.named_parameters()]
x_flat = flat_list(params).clone()
grad_fn = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(0, 0, 0))


def bench(n_s, dtype, chlast, label, iters=30):
    views = []
    off = 0
    for p in params:
        n = p.numel()
        views.append(x_flat[off:off + n].view_as(p))
        off += n
    theta = {k: v.unsqueeze(0).expand(n_s, *v.shape).clone().to(dtype) for k, v in zip(names, views)}
    if chlast and False:
        for k in theta:
            if theta[k].dim() == 5:
                theta[k] = theta[k].contiguous(memory_format=torch.channels_last)
    xb = xtr[:n_s * 50].view(n_s, 50, *xtr.shape[1:]).to(dtype)
    if chlast and False:
        xb = xb.contiguous(memory_format=torch.channels_last)
    yb = ytr[:n_s * 50].view(n_s, 50)

    def step():
        g = grad_fn(theta, xb, yb)
        with torch.no_grad():
            for k in theta:
                theta[k] = (theta[k].float() - 0.1 * g[k].float()).to(dtype)

    for _ in range(5):
        step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters * 1000
    print(f"{label:40s} {dt:7.1f} ms/step-group  ({dt / n_s:5.2f} ms per client-step)", flush=True)


for n_s in [10]:
    bench(n_s, torch.float32, False, "fp32 contiguous")
    bench(n_s, torch.float32, False, "fp32 contiguous (rep)")
    bench(n_s, torch.bfloat16, False, "bf16 contiguous")
    bench(n_s, torch.bfloat16, False, "bf16 contiguous")
bench(20, torch.bfloat16, False, "bf16 contiguous (n_s=20)")
bench(50, torch.bfloat16, False, "bf16 contiguous (n_s=50)")
