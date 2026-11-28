#!/usr/bin/env python3
"""Diagnostics 3: why is training slow? Sweep precision {bf16, fp32} x norm {GN2, GN32, BN} x momentum {0, 0.9};
also an exact check of the GPU augmentation against a padded reference, and torch.compile timing."""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import models  # noqa: E402
from data import load_dataset  # noqa: E402
from utils import gpu_augment  # noqa: E402

device = "cuda"
torch.manual_seed(0)

# ---------------------------------------------------------------- exact augmentation check
x = torch.randn(3, 3, 8, 8, device=device)
pad = 2
out = gpu_augment(x.clone(), pad=pad)
xp = F.pad(x, (pad,) * 4, mode="reflect")
for b in range(3):
    best = (0.0, None)
    for fy in (False, True):
        for dy in range(2 * pad + 1):
            for dx in range(2 * pad + 1):
                ref = xp[b:b + 1, :, dy:dy + 8, dx:dx + 8]
                got = out[b:b + 1].flip(-1) if fy else out[b:b + 1]
                frac = float((ref == got).float().mean())
                if frac > best[0]:
                    best = (frac, (dy, dx, fy))
    print(f"augment check image {b}: exact-match fraction {best[0]:.3f} (shift,flip)={best[1]}", flush=True)

xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", "data", device)


class BNNet(models.ResNetGN):
    def _make_norm(self, ch):
        return nn.BatchNorm2d(ch)


def build(norm):
    m = models.ResNetGN(n_cls)
    if norm != "gn2":
        for name, mod in m.named_modules():
            if isinstance(mod, nn.GroupNorm):
                new = nn.BatchNorm2d(mod.num_channels) if norm == "bn" else nn.GroupNorm(32, mod.num_channels)
                setattr(m, name, new) if "." not in name else setattr(m.get_submodule(".".join(name.split(".")[:-1])), name.split(".")[-1], new)
    return m


def train(norm, bf16, mom, steps=200, lr=0.1, wd=5e-4, compile_model=False, label=""):
    torch.manual_seed(0)
    model = build(norm).to(device).to(memory_format=torch.channels_last)
    if compile_model:
        model = torch.compile(model)
    params = list(model.parameters())
    model.train()
    B = 50
    perm = torch.randperm(xtr.shape[0], device=device)
    vel = [torch.zeros_like(p) for p in params]
    t0 = time.time()
    for step in range(steps):
        idx = perm[step * B:(step + 1) * B]
        xb = gpu_augment(xtr[idx]).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            loss = F.cross_entropy(model(xb), ytr[idx])
        g = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, gr, v in zip(params, g, vel):
                upd = gr.float() + wd * p
                if mom > 0:
                    v.mul_(mom).add_(upd)
                    p.add_(v, alpha=-lr)
                else:
                    p.add_(upd, alpha=-lr)
    model.eval()
    c = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for s0 in range(0, xte.shape[0], 1000):
            c += int((model(xte[s0:s0 + 1000]).argmax(1) == yte[s0:s0 + 1000]).sum())
    print(f"{label:34s} loss {float(loss.detach()):.3f} test acc {100.0 * c / xte.shape[0]:5.2f} | "
          f"{(time.time() - t0) / steps * 1000:5.1f} ms/step", flush=True)


for norm in ["gn2", "gn32", "bn"]:
    for bf16 in [True, False]:
        train(norm, bf16, 0.0, label=f"{norm} {'bf16' if bf16 else 'fp32'} mom0")
for norm in ["gn2", "bn"]:
    train(norm, True, 0.9, label=f"{norm} bf16 mom0.9")
train("gn2", True, 0.0, lr=0.05, label="gn2 bf16 mom0 lr0.05")
train("gn2", True, 0.0, lr=0.2, label="gn2 bf16 mom0 lr0.2")
train("gn2", True, 0.0, steps=400, label="gn2 bf16 mom0 400 steps")
train("gn2", True, 0.0, compile_model=True, label="gn2 bf16 mom0 compiled")
