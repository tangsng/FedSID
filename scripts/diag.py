#!/usr/bin/env python3
"""Diagnostics: centralised training with the exact data pipeline / model used by the FL code.

Sweeps {autocast, cudnn.benchmark, channels_last} and reports loss every 20 steps plus the
step time, so that numerical or performance problems can be attributed to one switch.
"""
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
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", "data", device)
print("train", xtr.shape, xtr.dtype, "mean", float(xtr.mean()), "std", float(xtr.std()),
      "label range", int(ytr.min()), int(ytr.max()), flush=True)


@torch.no_grad()
def eval_model(model, bs=1000):
    model.eval()
    c = 0
    for s in range(0, xte.shape[0], bs):
        out = model(xte[s:s + bs].contiguous(memory_format=torch.channels_last)).float()
        c += int((out.argmax(1) == yte[s:s + bs]).sum())
    return 100.0 * c / xte.shape[0]


for autocast in [True, False]:
    for bench in [True, False]:
        for ch_last in [True, False]:
            torch.backends.cudnn.benchmark = bench
            torch.manual_seed(0)
            model = build_model("resnet18gn", n_cls).to(device)
            if ch_last:
                model = model.to(memory_format=torch.channels_last)
            params = list(model.parameters())
            amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast)
            with torch.no_grad(), amp:
                print(f"init test acc {eval_model(model):.2f}", flush=True)
            model.train()
            n, B = xtr.shape[0], 50
            perm = torch.randperm(n, device=device)
            t0 = time.time()
            losses = []
            for step in range(200):
                idx = perm[step * B:(step + 1) * B]
                xb = gpu_augment(xtr[idx])
                if ch_last:
                    xb = xb.contiguous(memory_format=torch.channels_last)
                yb = ytr[idx]
                with amp:
                    loss = F.cross_entropy(model(xb), yb)
                g = torch.autograd.grad(loss, params)
                with torch.no_grad():
                    for p, gr in zip(params, g):
                        p.add_(gr.float() + 5e-4 * p, alpha=-0.1)
                losses.append(float(loss))
                if (step + 1) % 20 == 0:
                    print(f"autocast={autocast} bench={bench} chlast={ch_last} step {step + 1:3d} "
                          f"loss {sum(losses[-20:]) / 20:.3f} | {(time.time() - t0) / (step + 1) * 1000:.1f} ms/step", flush=True)
            with torch.no_grad(), amp:
                print(f"  -> test acc {eval_model(model):.2f}", flush=True)
