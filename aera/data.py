"""MNIST / Fashion-MNIST as in-memory tensors (no DataLoader overhead on CPU)."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

DATA_ROOT = os.environ.get('AERA_DATA', '/home/user/data')
STATS = {'mnist': (0.1307, 0.3081), 'fashion': (0.2860, 0.3530)}


def load(name: str, train: bool, root: str = DATA_ROOT):
    import torchvision
    cls = {'mnist': torchvision.datasets.MNIST, 'fashion': torchvision.datasets.FashionMNIST}[name]
    ds = cls(root, train=train, download=True)
    x = ds.data.float().div(255.0)
    mean, std = STATS[name]
    x = F.pad(x, (2, 2, 2, 2))                    # 28 -> 32, background stays 0 before normalising
    x = ((x - mean) / std).unsqueeze(1)
    return x, ds.targets.clone()


def random_shift(x: torch.Tensor, max_shift: int = 2, generator=None) -> torch.Tensor:
    """Translate each image by up to max_shift pixels (pad with the background value)."""
    Bi = x.shape[0]
    bg = x[:, :, 0, 0].reshape(Bi, 1, 1, 1)
    p = max_shift
    xp = F.pad(x - bg, (p, p, p, p)) + bg
    dy = torch.randint(0, 2 * p + 1, (Bi,), generator=generator)
    dx = torch.randint(0, 2 * p + 1, (Bi,), generator=generator)
    H, W = x.shape[-2:]
    iy = (dy.view(Bi, 1) + torch.arange(H).view(1, H))
    ix = (dx.view(Bi, 1) + torch.arange(W).view(1, W))
    b = torch.arange(Bi).view(Bi, 1, 1)
    return xp[b, 0, iy.view(Bi, H, 1), ix.view(Bi, 1, W)].unsqueeze(1)
