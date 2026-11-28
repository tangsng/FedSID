"""Datasets and non-IID partitions.

Supported datasets  : CIFAR-10, CIFAR-100 (torchvision), SVHN (optional).
Supported partitions: 'dir'    - Dirichlet(alpha) label skew (Hsu et al., 2019)
                      'shards' - pathological partition (each client owns `shards` label shards)
                      'iid'    - uniform random split
The whole dataset is returned as GPU tensors; client indices index into them.
"""
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from utils import gpu_normalize

NORM = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "emnist": ((0.1307, 0.1307, 0.1307), (0.3081, 0.3081, 0.3081)),
}


def load_dataset(name: str, root: str, device: str):
    """Return (x_train, y_train, x_test, y_test, n_classes) with tensors on `device`."""
    name = name.lower()
    if name == "cifar10":
        tr, te, n_cls = torchvision.datasets.CIFAR10(root, train=True, download=True), \
            torchvision.datasets.CIFAR10(root, train=False, download=True), 10
    elif name == "cifar100":
        tr, te, n_cls = torchvision.datasets.CIFAR100(root, train=True, download=True), \
            torchvision.datasets.CIFAR100(root, train=False, download=True), 100
    elif name == "svhn":
        tr, te, n_cls = torchvision.datasets.SVHN(root, split="train", download=True), \
            torchvision.datasets.SVHN(root, split="test", download=True), 10
    elif name == "emnist":
        tr, te, n_cls = torchvision.datasets.EMNIST(root, split="byclass", train=True, download=True), \
            torchvision.datasets.EMNIST(root, split="byclass", train=False, download=True), 62
    else:
        raise ValueError(name)
    mean, std = NORM[name]

    if name == "emnist":
        def prep(d, n):
            y = torch.as_tensor(np.asarray(d.targets), dtype=torch.long)
            # EMNIST byclass has ~814k train samples; subsample to n (fixed seed) to match the CIFAR scale
            g = torch.Generator().manual_seed(42)
            idx = torch.randperm(len(y), generator=g)[:n]
            x = torch.from_numpy(np.ascontiguousarray(d.data))[idx]  # [n, 28, 28] uint8
            x = x.float().div_(255.0).transpose(1, 2)                # correct the torchvision EMNIST rotation
            x = F.pad(x, (2, 2, 2, 2)).unsqueeze(1).repeat(1, 3, 1, 1)  # 28 -> 32, 1 -> 3 channels
            x = gpu_normalize(x, mean, std)
            return x.to(device), y[idx].to(device)
        xtr, ytr = prep(tr, 50000)
        xte, yte = prep(te, 10000)
        return xtr, ytr, xte, yte, n_cls

    def prep(d):
        x = torch.from_numpy(np.ascontiguousarray(d.data))
        if x.dim() == 4 and x.shape[-1] == 3 and not isinstance(d, torchvision.datasets.SVHN):  # CIFAR: NHWC
            x = x.permute(0, 3, 1, 2)
        x = x.float().div_(255.0)
        x = gpu_normalize(x, mean, std)
        y = torch.as_tensor(np.asarray(d.labels if hasattr(d, "labels") else d.targets), dtype=torch.long)
        return x.to(device), y.to(device)

    xtr, ytr = prep(tr)
    xte, yte = prep(te)
    return xtr, ytr, xte, yte, n_cls


# --------------------------------------------------------------------------- #
# Partitions (all take a numpy label array and return a list of index arrays)
# --------------------------------------------------------------------------- #
def dirichlet_partition(labels: np.ndarray, n_clients: int, alpha: float, rng: np.random.RandomState,
                        min_size: int = 10, max_tries: int = 2000):
    """Dirichlet(alpha) partition following Hsu et al. (2019).

    For every class, the class indices are shuffled and split across clients with
    proportions drawn from Dirichlet(alpha * ones(n_clients)); clients that are already
    full are down-weighted. Re-sample until every client holds >= `min_size` samples.
    """
    n = len(labels)
    n_cls = int(labels.max()) + 1
    cls_idx = [np.where(labels == c)[0] for c in range(n_cls)]
    for _ in range(max_tries):
        parts = [[] for _ in range(n_clients)]
        for c in range(n_cls):
            idx_c = cls_idx[c].copy()
            rng.shuffle(idx_c)
            props = rng.dirichlet(np.repeat(alpha, n_clients))
            # keep client sizes roughly balanced: penalise clients already above the mean
            props = np.array([p * (len(parts[k]) < n / n_clients) for k, p in enumerate(props)])
            props = props / props.sum()
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx_c, cuts)):
                parts[k].extend(chunk.tolist())
        sizes = [len(p) for p in parts]
        if min(sizes) >= min_size:
            break
    for p in parts:
        rng.shuffle(p)
    return [np.asarray(p, dtype=np.int64) for p in parts]


def shards_partition(labels: np.ndarray, n_clients: int, shards_per_client: int, rng: np.random.RandomState):
    """Pathological non-IID partition: sort by label, cut into n_clients*shards shards,
    shuffle the shards and hand `shards_per_client` shards to each client."""
    n = len(labels)
    n_shards = n_clients * shards_per_client
    order = np.argsort(labels, kind="stable")
    shards = np.array_split(order, n_shards)
    perm = rng.permutation(n_shards)
    parts = [np.concatenate([shards[perm[k * shards_per_client + j]] for j in range(shards_per_client)])
             for k in range(n_clients)]
    for p in parts:
        rng.shuffle(p)
    return [p.astype(np.int64) for p in parts]


def dirichlet_partition_balanced(labels: np.ndarray, n_clients: int, alpha: float, rng: np.random.RandomState,
                                 sinkhorn_iters: int = 300):
    """Label-skewed partition with *equal client sizes*.

    Every client receives exactly n/N samples.  Its class proportions are drawn from
    Dirichlet(alpha) and then rescaled with a few Sinkhorn iterations so that the row sums
    equal n/N and the column sums equal the class sizes; a largest-remainder rounding (rows)
    followed by a small greedy repair (columns) yields an integer assignment in which every
    sample is used exactly once.  Compared with the quantity-skewed partition of Hsu et al.
    this removes tiny clients, so that "E local epochs" means the same number of local steps
    for every client.
    """
    n = len(labels)
    n_cls = int(labels.max()) + 1
    per_client = n // n_clients
    col_tot = np.bincount(labels, minlength=n_cls).astype(float)
    P = rng.dirichlet([alpha] * n_cls, size=n_clients)            # [M, C]
    D = P * per_client
    for _ in range(sinkhorn_iters):                               # Sinkhorn scaling of rows and columns
        D *= (per_client / D.sum(1, keepdims=True))
        D *= (col_tot / D.sum(0, keepdims=True))
    R = np.floor(D).astype(int)
    frac = D - R
    for k in range(n_clients):                                    # rows -> exactly per_client (largest remainder)
        rem = per_client - int(R[k].sum())
        if rem > 0:
            R[k, np.argsort(-frac[k])[:rem]] += 1
    for c in range(n_cls):                                        # columns -> exactly the class size (greedy repair)
        excess = int(R[:, c].sum() - col_tot[c])
        while excess > 0:
            deficits = np.where(R.sum(0) < col_tot)[0]
            k = int(rng.choice(np.where(R[:, c] > 0)[0]))
            c2 = int(rng.choice(deficits))
            R[k, c] -= 1
            R[k, c2] += 1
            excess -= 1
    cls_idx = [np.where(labels == c)[0] for c in range(n_cls)]
    for lst in cls_idx:
        rng.shuffle(lst)
    parts = []
    for k in range(n_clients):
        idx = []
        for c in range(n_cls):
            take = int(R[k, c])
            idx.extend(cls_idx[c][:take])
            cls_idx[c] = cls_idx[c][take:]
        parts.append(np.asarray(idx, dtype=np.int64))
    for p in parts:
        rng.shuffle(p)
    return parts


def iid_partition(labels: np.ndarray, n_clients: int, rng: np.random.RandomState):
    perm = rng.permutation(len(labels))
    return [p.astype(np.int64) for p in np.array_split(perm, n_clients)]


def partition_labels(labels: np.ndarray, n_clients: int, kind: str, alpha: float, shards: int, rng: np.random.RandomState,
                     balanced: bool = True):
    if kind == "dir":
        return dirichlet_partition_balanced(labels, n_clients, alpha, rng) if balanced else dirichlet_partition(labels, n_clients, alpha, rng)
    if kind == "shards":
        return shards_partition(labels, n_clients, shards, rng)
    if kind == "iid":
        return iid_partition(labels, n_clients, rng)
    raise ValueError(kind)


def partition_stats(labels: np.ndarray, parts):
    """Summary statistics of a partition (sizes, class coverage, label-distribution entropy)."""
    n_cls = int(labels.max()) + 1
    sizes = np.array([len(p) for p in parts])
    ent, ncls = [], []
    for p in parts:
        cnt = np.bincount(labels[p], minlength=n_cls).astype(np.float64)
        q = cnt / cnt.sum()
        ent.append(float(-(q[q > 0] * np.log(q[q > 0])).sum()))
        ncls.append(int((cnt > 0).sum()))
    return {
        "size_min": int(sizes.min()), "size_max": int(sizes.max()), "size_mean": float(sizes.mean()),
        "label_entropy_mean": float(np.mean(ent)), "classes_per_client_mean": float(np.mean(ncls)),
        "classes_per_client_min": int(np.min(ncls)),
    }
