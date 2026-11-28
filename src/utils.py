"""Shared utilities: seeding, logging, tensor helpers and GPU-side data augmentation.

Everything in this project keeps the whole (small) dataset resident on the GPU to
avoid CPU dataloader bottlenecks; the federated round is then a pure GPU loop.
"""
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (CPU + all CUDA devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(log_file: str = None) -> logging.Logger:
    """Logger that writes to stdout (captured by the launcher) and optionally a file."""
    logger = logging.getLogger("fl")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# --------------------------------------------------------------------------- #
# Parameter-list helpers
# --------------------------------------------------------------------------- #
def flat_list(ts) -> torch.Tensor:
    """Concatenate a list of tensors into one flat vector (detached)."""
    return torch.cat([t.detach().reshape(-1) for t in ts])


def clone_list(ts, device=None):
    """Clone a list of tensors (optionally moving them to `device`)."""
    return [t.detach().clone().to(device) if device is not None else t.detach().clone() for t in ts]


def copy_into(dst, src) -> None:
    """Copy tensor list `src` into tensor list `dst` (same shapes)."""
    with torch.no_grad():
        for d, s in zip(dst, src):
            d.copy_(s.detach())


def list_add(a, b, alpha: float = 1.0):
    """Return a new list a + alpha * b."""
    return [x + alpha * y for x, y in zip(a, b)]


def list_sub(a, b):
    """Return a new list a - b."""
    return [x - y for x, y in zip(a, b)]


def list_scale(a, s: float):
    """Return a new list s * a."""
    return [x * s for x in a]


def list_mean(list_of_lists):
    """Element-wise mean over a list of tensor lists."""
    n = len(list_of_lists)
    out = [torch.zeros_like(t) for t in list_of_lists[0]]
    for lst in list_of_lists:
        for o, t in zip(out, lst):
            o += t
    return [o / n for o in out]


def list_dot(a, b) -> torch.Tensor:
    """Inner product between two tensor lists."""
    return sum(torch.dot(x.reshape(-1).float(), y.reshape(-1).float()) for x, y in zip(a, b))


def list_norm(a) -> torch.Tensor:
    """L2 norm of a tensor list."""
    return torch.sqrt(sum(torch.sum(x.float() ** 2) for x in a))


# --------------------------------------------------------------------------- #
# GPU-side augmentation (batched, no CPU round trip)
# --------------------------------------------------------------------------- #
def gpu_augment(x: torch.Tensor, pad: int = 4, flip: bool = True) -> torch.Tensor:
    """Random crop (with reflection padding) + random horizontal flip, per image, on the GPU.

    x: [B, C, H, W] normalized images. Returns a tensor of the same shape.
    `flip=False` disables the horizontal flip (used for grayscale / non-mirror-symmetric data such as EMNIST).
    """
    b, c, h, w = x.shape
    dev = x.device
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    dx = torch.randint(0, 2 * pad + 1, (b,), device=dev)
    dy = torch.randint(0, 2 * pad + 1, (b,), device=dev)
    ar_h = torch.arange(h, device=dev)
    ar_w = torch.arange(w, device=dev)
    rows = (dy[:, None] + ar_h[None, :])           # [B, H]
    cols = (dx[:, None] + ar_w[None, :])           # [B, W]
    bidx = torch.arange(b, device=dev)[:, None, None]
    # advanced indexing -> [B, H, W, C]; move channel back
    out = xp[bidx, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).contiguous()
    if flip:
        flipm = torch.rand(b, device=dev) < 0.5
        out[flipm] = out[flipm].flip(-1)
    return out


def gpu_normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    """Channel-wise normalization for a [N, C, H, W] float tensor in [0, 1]."""
    m = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x - m) / s
