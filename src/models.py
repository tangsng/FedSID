"""Model architectures.

* resnet18gn : standard ResNet-18 (CIFAR stem, no max-pool) with BatchNorm replaced by
               GroupNorm(2, C) - the usual choice in federated learning because batch
               statistics are not meaningful with small local datasets.
* cnn        : the 2-conv / 2-fc network used by FedDyn / SCAFFOLD on CIFAR (no norm).
"""
import torch
import torch.nn as nn


def _gn(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(2, ch)


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.n1 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.n2 = _gn(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), _gn(out_ch))

    def forward(self, x):
        out = torch.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)


class ResNetGN(nn.Module):
    def __init__(self, n_classes: int, width: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.n1 = _gn(width)
        cfg = [(width, 1), (width * 2, 2), (width * 4, 2), (width * 8, 2)]
        layers, in_ch = [], width
        for out_ch, stride in cfg:
            layers.append(nn.Sequential(BasicBlock(in_ch, out_ch, stride), BasicBlock(out_ch, out_ch, 1)))
            in_ch = out_ch
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(width * 8, n_classes)

    def forward(self, x):
        out = torch.relu(self.n1(self.conv1(x)))
        out = self.layers(out)
        out = torch.flatten(nn.functional.adaptive_avg_pool2d(out, 1), 1)
        return self.fc(out)


class SmallCNN(nn.Module):
    """2 conv (64 x 5x5) + 2 fc (394, n_classes); ~1.2M parameters."""

    def __init__(self, n_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5)
        self.conv2 = nn.Conv2d(64, 64, 5)
        self.fc1 = nn.Linear(64 * 5 * 5, 394)
        self.fc2 = nn.Linear(394, n_classes)

    def forward(self, x):
        x = torch.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = torch.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = torch.flatten(x, 1)
        return self.fc2(torch.relu(self.fc1(x)))


def build_model(name: str, n_classes: int) -> nn.Module:
    name = name.lower()
    if name == "resnet18gn":
        return ResNetGN(n_classes)
    if name == "cnn":
        return SmallCNN(n_classes)
    if name == "mlp":                      # deterministic test model (no convolutions / nondeterministic kernels)
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 256), nn.ReLU(), nn.Linear(256, n_classes))
    raise ValueError(name)
