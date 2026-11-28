#!/usr/bin/env python3
"""Diagnostics 2: (a) correctness of the GPU augmentation, (b) activation / logit scale at init,
(c) learning speed with and without augmentation, (d) effect of a zero-init residual variant."""
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from utils import gpu_augment  # noqa: E402

device = "cuda"
torch.manual_seed(0)

# ---------------------------------------------------------------- (a) augmentation check
x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8).to(device)
out = gpu_augment(x.clone(), pad=2)
print("augment: in", tuple(x.shape), "out", tuple(out.shape), "finite", bool(torch.isfinite(out).all()), flush=True)
for b in range(2):
    best = (0.0, None, None)
    for fy in (False, True):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ref = x[b:b + 1, :, 2 + dy:6 + dy, 2 + dx:6 + dx]
                got = out[b:b + 1, :, 1:5, 1:5]
                if fy:
                    got = got.flip(-1)
                frac = float((ref == got).float().mean())
                if frac > best[0]:
                    best = (frac, (dy, dx), fy)
    print(f"  image {b}: best match fraction {best[0]:.3f} at shift {best[1]} flipped={best[2]}", flush=True)

# ---------------------------------------------------------------- (b) activation scale at init
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", "data", device)
model = build_model("resnet18gn", n_cls).to(device)
feats = {}
model.layers.register_forward_hook(lambda m, i, o: feats.__setitem__("h", o.detach()))


@torch.no_grad()
def scales(m, xb):
    out = m(xb)
    return float(feats["h"].std()), float(out.std()), float(F.cross_entropy(out, ytr[:xb.shape[0]]))


xb = xtr[:512].contiguous(memory_format=torch.channels_last)
print(f"init default: feature std {scales(model, xb)[0]:.2f}", flush=True)
s = scales(model, xb)
print(f"init default: feature std {s[0]:.2f} | logit std {s[1]:.2f} | loss {s[2]:.3f}", flush=True)

# zero-init residual variant: second GroupNorm gamma = 0 in every block
for blk in model.layers:
    for basic in blk:
        torch.nn.init.zeros_(basic.n2.weight)
s = scales(model, xb)
print(f"init zero-gamma: feature std {s[0]:.2f} | logit std {s[1]:.2f} | loss {s[2]:.3f}", flush=True)


# ---------------------------------------------------------------- (c) learning speed
def train(model, aug, steps=200, lr=0.1, wd=5e-4, label=""):
    params = list(model.parameters())
    model.train()
    B = 50
    perm = torch.randperm(xtr.shape[0], device=device)
    t0 = time.time()
    for step in range(steps):
        idx = perm[step * B:(step + 1) * B]
        xb = xtr[idx]
        if aug:
            xb = gpu_augment(xb)
        xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(xb), ytr[idx])
        g = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, gr in zip(params, g):
                p.add_(gr.float() + wd * p, alpha=-lr)
        if (step + 1) % 50 == 0:
            print(f"  {label} step {step + 1}: loss {float(loss):.3f} | {(time.time() - t0) / (step + 1) * 1000:.1f} ms/step", flush=True)
    model.eval()
    c = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, xte.shape[0], 1000):
            c += int((model(xte[s0:s0 + 1000]).argmax(1) == yte[s0:s0 + 1000]).sum())
    print(f"  {label} -> test acc {100.0 * c / xte.shape[0]:.2f}", flush=True)


torch.manual_seed(0)
train(build_model("resnet18gn", n_cls).to(device).to(memory_format=torch.channels_last), aug=False, label="default, no aug")
torch.manual_seed(0)
train(build_model("resnet18gn", n_cls).to(device).to(memory_format=torch.channels_last), aug=True, label="default, aug")
torch.manual_seed(0)
m = build_model("resnet18gn", n_cls)
for blk in m.layers:
    for basic in blk:
        torch.nn.init.zeros_(basic.n2.weight)
train(m.to(device).to(memory_format=torch.channels_last), aug=True, label="zero-gamma, aug")
