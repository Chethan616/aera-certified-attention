"""Token orderings for 2-D feature maps.

Morton (Z-order) puts every aligned 2^k x 2^k window in a contiguous run of 4^k tokens, so one
ordering serves block sizes 4, 16, 64, 256, ... at the same time (and a quadtree for free).
"""
from __future__ import annotations

import torch


def _interleave(y: torch.Tensor, x: torch.Tensor, bits: int) -> torch.Tensor:
    code = torch.zeros_like(y)
    for i in range(bits):
        code |= ((x >> i) & 1) << (2 * i)
        code |= ((y >> i) & 1) << (2 * i + 1)
    return code


def morton_permutation(H: int, W: int) -> torch.Tensor:
    """perm[i] = raster index (y*W + x) of the i-th token in Morton order. H, W powers of two."""
    if H & (H - 1) or W & (W - 1) or H != W:
        raise ValueError('Morton order needs a square power-of-two grid')
    bits = H.bit_length() - 1
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    code = _interleave(yy.reshape(-1), xx.reshape(-1), bits)
    return torch.argsort(code)


def inverse_permutation(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(len(perm))
    return inv


def block_map(values_per_block: torch.Tensor, H: int, W: int, m: int, perm: torch.Tensor) -> torch.Tensor:
    """Spread a per-block quantity (..., B) back to an (..., H, W) image for plotting."""
    B = H * W // m
    per_token_morton = values_per_block.unsqueeze(-1).expand(*values_per_block.shape, m).reshape(*values_per_block.shape[:-1], B * m)
    raster = torch.empty_like(per_token_morton)
    raster[..., perm] = per_token_morton
    return raster.reshape(*values_per_block.shape[:-1], H, W)


def token_map(values_per_token: torch.Tensor, H: int, W: int, perm: torch.Tensor) -> torch.Tensor:
    """Morton-ordered per-token values (..., n) -> raster image (..., H, W)."""
    raster = torch.empty_like(values_per_token)
    raster[..., perm] = values_per_token
    return raster.reshape(*values_per_token.shape[:-1], H, W)
