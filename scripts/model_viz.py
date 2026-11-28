#!/usr/bin/env python3
"""Post-hoc visualisations computed from *real* data and saved *real* final models.

1. Loss landscape (filter-normalised random directions, Li et al., 2018) around the final global model
   of FedAvg / FedDyn / FedSID (CIFAR-10, Dirichlet 0.1, seed 42, 200 rounds; the models are written by
   `src/main.py --save_model`).
2. t-SNE embedding of the penultimate-layer features of the whole test set for the same three models,
   plus a class-separability index tr(S_b) / tr(S_w) of those features.
3. Label-count matrices (clients x classes) of the partitions used in the paper (seed 42).

Outputs (all consumed by scripts/make_figures.py):
   results/viz_landscape.npz, results/viz_tsne.npz, results/viz_partitions.npz, results/viz_summary.json
Usage: python3 scripts/model_viz.py        (run on the GPU server)
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_dataset, partition_labels  # noqa: E402
from models import build_model  # noqa: E402

DEV = "cuda"
RES = os.path.join(ROOT, "results")
METHODS = [("fedavg", "FedAvg"), ("feddyn", "FedDyn"), ("ours", "FedSID")]
_sp = os.path.join(RES, "viz_summary.json")
summary = json.load(open(_sp)) if os.path.exists(_sp) else {}

xtr, ytr, xte, yte, n_cls = load_dataset("cifar10", os.path.join(ROOT, "data"), DEV)

# --------------------------------------------------------------------------- 1. loss landscape
# a fixed un-augmented subset of the test set is used for the loss evaluations
g = torch.Generator(device="cpu").manual_seed(0)
sub = torch.randperm(xte.shape[0], generator=g)[:4096].to(DEV)
xs, ys = xte[sub], yte[sub]


def load_flat(path):
    ck = torch.load(path, map_location="cpu")
    model = build_model(ck["model"], ck["n_cls"])
    params = list(model.parameters())
    views, off = [], 0
    for p in params:
        n = p.numel()
        views.append(ck["flat"][off:off + n].view_as(p))
        off += n
    return model, params, [v.clone() for v in views], ck


def filter_normalised_direction(params, gen):
    d = []
    for p in params:
        noise = torch.randn(p.shape, generator=gen)
        v = noise * p.detach().abs()
        v = v / (v.norm() + 1e-12)
        d.append(v)
    return d


def set_weights(params, theta, d1, d2, a, b):
    with torch.no_grad():
        for p, w, u, v in zip(params, theta, d1, d2):
            p.copy_((w + a * u + b * v).to(DEV))


def loss_on(model):
    model.eval()
    with torch.no_grad():
        out = []
        for i in range(0, xs.shape[0], 1024):
            out.append(F.cross_entropy(model(xs[i:i + 1024].to(memory_format=torch.channels_last)), ys[i:i + 1024], reduction="sum"))
        return float(torch.stack(out).sum() / xs.shape[0])


grid = np.linspace(-1.0, 1.0, 25)
RUN_LAND = not os.path.exists(os.path.join(RES, "viz_landscape.npz"))
RUN_TSNE = not os.path.exists(os.path.join(RES, "viz_tsne.npz"))
landscapes = {}
for m, lab in (METHODS if RUN_LAND else []):
    path = os.path.join(RES, f"weights_viz_{m}.pt")
    if not os.path.exists(path):
        print("missing", path)
        continue
    model, params, theta, ck = load_flat(path)
    model = model.to(DEV).to(memory_format=torch.channels_last)
    gen = torch.Generator().manual_seed(1234)
    d1 = filter_normalised_direction(theta, gen)
    d2 = filter_normalised_direction(theta, gen)
    Z = np.zeros((len(grid), len(grid)))
    for i, a in enumerate(grid):
        for j, b in enumerate(grid):
            set_weights(params, theta, d1, d2, float(a), float(b))
            Z[i, j] = loss_on(model)
    c = len(grid) // 2
    half = (np.abs(grid) <= 0.5)
    landscapes[m] = Z
    summary[f"landscape_{m}"] = {
        "center_loss": float(Z[c, c]), "max_loss": float(Z.max()), "sharpness_full": float(Z.max() - Z[c, c]),
        "sharpness_half": float(Z[half][:, half].max() - Z[c, c]), "final_acc_of_saved_run": ck["final_acc"],
    }
    print(lab, summary[f"landscape_{m}"])
if landscapes:
    np.savez(os.path.join(RES, "viz_landscape.npz"), grid=grid, **landscapes)


# --------------------------------------------------------------------------- 2. t-SNE of features
def features_of(model, x):
    """Penultimate-layer features of models.SmallCNN (relu(fc1(.))) computed with plain module calls."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, x.shape[0], 1024):
            xb = x[i:i + 1024].to(memory_format=torch.channels_last)
            h = torch.max_pool2d(torch.relu(model.conv1(xb)), 2)
            h = torch.max_pool2d(torch.relu(model.conv2(h)), 2)
            h = h.flatten(1)
            outs.append(torch.relu(model.fc1(h)))
    return torch.cat(outs)


def separability(feat, y):
    mu = feat.mean(0)
    sw, sb = 0.0, 0.0
    for c in range(int(y.max()) + 1):
        fc = feat[y == c]
        mc = fc.mean(0)
        sw += float(((fc - mc) ** 2).sum())
        sb += float(fc.shape[0] * ((mc - mu) ** 2).sum())
    return sb / sw


from sklearn.manifold import TSNE  # noqa: E402

emb = {}
for m, lab in (METHODS if RUN_TSNE else []):
    path = os.path.join(RES, f"weights_viz_{m}.pt")
    if not os.path.exists(path):
        continue
    model, params, theta, ck = load_flat(path)
    model = model.to(DEV).to(memory_format=torch.channels_last)
    with torch.no_grad():
        for p, w in zip(params, theta):
            p.copy_(w.to(DEV))
    feat = features_of(model, xte).cpu().numpy()
    acc = float((model(xte).argmax(1) == yte).float().mean())
    z = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(feat.astype(np.float32))
    emb[m] = z.astype(np.float32)
    summary[f"tsne_{m}"] = {"test_acc": acc, "separability": separability(feat, yte.cpu().numpy()), "final_acc_of_saved_run": ck["final_acc"]}
    print(lab, summary[f"tsne_{m}"])
if emb:
    np.savez(os.path.join(RES, "viz_tsne.npz"), y=yte.cpu().numpy(), **emb)

# --------------------------------------------------------------------------- 3. label-distribution matrices
mats = {}
for lab_, kind, a, sh in [("dir1.0", "dir", 1.0, 2), ("dir0.5", "dir", 0.5, 2), ("dir0.1", "dir", 0.1, 2), ("shards2", "shards", 0.1, 2)]:
    rng = np.random.RandomState(42)
    parts = partition_labels(ytr.cpu().numpy(), 100, kind, a, sh, rng, balanced=True)
    y_np = ytr.cpu().numpy()
    mat = np.stack([np.bincount(y_np[p], minlength=n_cls) for p in parts])     # [clients, classes]
    mats[lab_] = mat
    summary[f"partition_{lab_}"] = {"classes_per_client_mean": float((mat > 0).sum(1).mean()),
                                    "max_class_share_mean": float((mat.max(1) / mat.sum(1, keepdims=True)).mean())}
# CIFAR-100, Dirichlet(0.1): the setting with the widest label support per client
_, ytr100, _, _, n100 = load_dataset("cifar100", os.path.join(ROOT, "data"), DEV)
rng = np.random.RandomState(42)
parts = partition_labels(ytr100.cpu().numpy(), 100, "dir", 0.1, 2, rng, balanced=True)
y_np = ytr100.cpu().numpy()
mat = np.stack([np.bincount(y_np[p], minlength=n100) for p in parts])
mats["c100_dir0.1"] = mat
summary["partition_c100_dir0.1"] = {"classes_per_client_mean": float((mat > 0).sum(1).mean()),
                                    "max_class_share_mean": float((mat.max(1) / mat.sum(1, keepdims=True)).mean())}
np.savez(os.path.join(RES, "viz_partitions.npz"), **mats)
json.dump(summary, open(os.path.join(RES, "viz_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))

# --------------------------------------------------------------------------- 4. basin width of the landscapes
# fraction of the (filter-normalised) plane in which the loss stays below a fixed threshold; computed from
# the stored grids, so this block is cheap and can be re-run on its own
_lp = os.path.join(RES, "viz_landscape.npz")
if os.path.exists(_lp):
    _d = np.load(_lp)
    for _m, _ in METHODS:
        if _m in _d.files:
            _z = _d[_m]
            summary[f"basin_{_m}"] = {f"frac_below_{t}": float((_z <= t).mean()) for t in (0.9, 1.0, 1.1)}
            summary[f"basin_{_m}"]["min_loss"] = float(_z.min())
            summary[f"basin_{_m}"]["max_loss"] = float(_z.max())
    json.dump(summary, open(os.path.join(RES, "viz_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("basin_")}, indent=1))
