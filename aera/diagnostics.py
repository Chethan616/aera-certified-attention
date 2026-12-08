"""Why is a key set cheap or expensive to certify? Within-block logit spread statistics."""
from __future__ import annotations

import torch

from .certify import coarse_pass
from .summaries import build_summaries


def _weighted_median(values: torch.Tensor, weights: torch.Tensor) -> float:
    order = values.flatten().argsort()
    cw = weights.flatten()[order].cumsum(0)
    cw = cw / cw[-1]
    i = int(torch.searchsorted(cw, torch.tensor(0.5, dtype=cw.dtype)))
    return float(values.flatten()[order][min(i, len(order) - 1)])


@torch.no_grad()
def spread_stats(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: int, s: float, rank=None) -> dict:
    """q: (..., nq, d), k/v: (..., n, d) in block order (float64 recommended).
    true range   = max_j |s q.(k_j - c_b)|   per (query, block): the within-block logit spread
    mass         = exact attention mass of the block
    bound ratio  = summary range bound eta / true range
    """
    summ = build_summaries(k, v, m, rank=rank)
    *lead, n, d = k.shape
    B = n // m
    z = s * torch.einsum('...qd,...nd->...qn', q, k)
    zb = z.reshape(*z.shape[:-1], B, m)
    a = s * torch.einsum('...qd,...bd->...qb', q, summ.c)
    true_rng = (zb - a.unsqueeze(-1)).abs().amax(-1)
    p = torch.softmax(z, -1).reshape(*z.shape[:-1], B, m).sum(-1)
    cp = coarse_pass(q, summ, s, mode='M')
    return dict(true_range_median=float(true_rng.median()),
                true_range_mass_weighted_median=_weighted_median(true_rng, p),
                bound_over_true_median=float((cp.eta / true_rng.clamp_min(1e-12)).median()),
                top_block_mass_median=float(p.amax(-1).median()),
                attention_entropy_median=float((-(torch.softmax(z, -1) * torch.log_softmax(z, -1)).sum(-1)).median()))
