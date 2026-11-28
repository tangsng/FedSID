#!/usr/bin/env python3
"""Diagnostics 4: learning curves (2000 steps) for norm / initialisation variants."""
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
xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", "data", device)


def build(norm="gn2", init="default", zero_gamma=False):
    m = models.ResNetGN(n_cls)
    if norm == "bn":
        for name, mod in m.named_modules():
            if isinstance(mod, nn.GroupNorm):
                parent = m.get_submodule(".".join(name.split(".")[:-1])) if "." in name else m
                setattr(parent, name.split(".")[-1], nn.BatchNorm2d(mod.num_channels))
    if init == "kaiming":
        for mod in m.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
    if zero_gamma:
        for blk in m.layers:
            for basic in blk:
                nn.init.zeros_(basic.n2.weight)
    return m


def train(label, steps=2000, lr=0.1, wd=5e-4, mom=0.0, **kw):
    torch.manual_seed(0)
    model = build(**kw).to(device).to(memory_format=torch.channels_last)
    params = list(model.parameters())
    model.train()
    B = 50
    n_steps_per_epoch = xtr.shape[0] // B
    perm = torch.randperm(xtr.shape[0], device=device)
    vel = [torch.zeros_like(p) for p in params]
    t0 = time.time()
    accs = []
    for step in range(steps):
        if step > 0 and step % n_steps_per_epoch == 0:       # new epoch -> reshuffle
            perm = torch.randperm(xtr.shape[0], device=device)
        idx = perm[(step % n_steps_per_epoch) * B:((step % n_steps_per_epoch) + 1) * B]
        xb = gpu_augment(xtr[idx]).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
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
        if (step + 1) % 250 == 0 or step + 1 == steps:
            model.eval()
            c = 0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for s0 in range(0, xte.shape[0], 1000):
                    c += int((model(xte[s0:s0 + 1000]).argmax(1) == yte[s0:s0 + 1000]).sum())
            accs.append(f"{step + 1}:{100.0 * c / xte.shape[0]:.1f}")
            model.train()
    print(f"{label:40s} acc {(' '.join(accs))} | {(time.time() - t0) / steps * 1000:.1f} ms/step", flush=True)


train("bn default", norm="bn")
train("gn2 default", norm="gn2")
train("gn2 kaiming", norm="gn2", init="kaiming")
train("gn2 kaiming zero-gamma", norm="gn2", init="kaiming", zero_gamma=True)
train("gn2 zero-gamma", norm="gn2", zero_gamma=True)
train("gn2 lr0.5", norm="gn2", lr=0.5)
train("gn2 lr0.02", norm="gn2", lr=0.02)
train("gn2 wd0", norm="gn2", wd=0.0)
