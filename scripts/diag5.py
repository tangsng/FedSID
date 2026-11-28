#!/usr/bin/env python3
"""Diagnostics 5: where does the time of one local SGD step go? (ResNet-18 GN, batch 50)"""
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from utils import gpu_augment  # noqa: E402

device = "cuda"
torch.backends.cudnn.benchmark = True
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", "data", device)


def bench(chlast, bf16, fp32_prec, label, steps=100):
    torch.backends.cudnn.allow_tf32 = fp32_prec
    torch.backends.cuda.matmul.allow_tf32 = fp32_prec
    torch.manual_seed(0)
    model = build_model("resnet18gn", n_cls).to(device)
    if chlast:
        model = model.to(memory_format=torch.channels_last)
    params = list(model.parameters())
    model.train()
    xb = xtr[:50]
    if chlast:
        xb = xb.contiguous(memory_format=torch.channels_last)
    yb = ytr[:50]
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16)

    def step_fn():
        with amp:
            loss = F.cross_entropy(model(xb), yb)
        g = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, gr in zip(params, g):
                p.add_(gr.float(), alpha=-0.1)

    for _ in range(20):
        step_fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        step_fn()
    torch.cuda.synchronize()
    tot = (time.time() - t0) / steps * 1000
    # forward only
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        with amp, torch.no_grad():
            model(xb)
    torch.cuda.synchronize()
    fwd = (time.time() - t0) / steps * 1000
    print(f"{label:44s} total {tot:6.2f} ms/step | fwd-only {fwd:5.2f} ms", flush=True)
    return model, params, xb, yb, amp, step_fn


m = bench(True, True, True, "channels_last + bf16 autocast + tf32")
bench(False, True, True, "contiguous + bf16 autocast + tf32")
bench(False, False, True, "contiguous + fp32 + tf32")
bench(False, False, False, "contiguous + fp32, no tf32")
bench(True, False, True, "channels_last + fp32 + tf32")
model, params, xb, yb, amp, step_fn = m
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(20):
        step_fn()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))
