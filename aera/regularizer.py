"""Certificate-aware training: a differentiable estimate of the coarse-pass certificate.

For a sample of queries we compute Psi_q(emptyset) = sum_b g_b / D0, the certified error of the
summary-only answer, relative to the mean value norm. Psi is what decides how many blocks must
be read exactly at serving time, so pushing it down during training makes certification cheap.
The loss uses log1p(Psi_rel / tau_ref), which stays finite when Psi is huge early in training.
"""
from __future__ import annotations

import torch

from .certify import phi


def certificate_surrogate(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: int, s: float,
                          n_query: int = 64, mode: str = 'M', generator=None) -> torch.Tensor:
    """q, k, v: (..., n, d) in block order. Returns Psi_rel for a random subset of queries (..., n_query).
    Uses full S_b and C_b and the ball/box range bounds (all differentiable, no eigendecomposition)."""
    *lead, n, d = k.shape
    dv = v.shape[-1]
    B = n // m
    idx = torch.randperm(n, generator=generator, device=q.device)[:n_query]
    qs = q[..., idx, :]
    mu = v.mean(-2, keepdim=True)
    Kb = k.reshape(*lead, B, m, d)
    Ub = (v - mu).reshape(*lead, B, m, dv)
    c = Kb.mean(-2)
    D = Kb - c.unsqueeze(-2)
    ubar = Ub.mean(-2)
    W = Ub - ubar.unsqueeze(-2)
    S = torch.einsum('...mi,...mj->...ij', D, D)
    C = torch.einsum('...mi,...mj->...ij', D, W)
    radius = D.norm(dim=-1).amax(-1)
    box = D.abs().amax(-2)
    omega = W.norm(dim=-1).amax(-1)
    unorm = Ub.norm(dim=-1)
    Uinf = unorm.flatten(-2).amax(-1)
    ubar_scale = unorm.flatten(-2).mean(-1)

    a = s * torch.einsum('...qd,...bd->...qb', qs, c)
    qn = qs.norm(dim=-1)
    eta = torch.minimum(s * qn.unsqueeze(-1) * radius.unsqueeze(-2),
                        s * torch.einsum('...qd,...bd->...qb', qs.abs(), box))
    Q = (s * s * torch.einsum('...qd,...bde,...qe->...qb', qs, S, qs)).clamp_min(0)
    pe, pme = phi(eta), phi(-eta)
    lo = m + pme * Q
    hi = m + pe * Q
    zhat = 0.5 * (lo + hi) if mode == 'M' else m + 0.5 * Q
    epsZ = torch.maximum(hi - zhat, zhat - lo)
    epsN = ubar.norm(dim=-1).unsqueeze(-2) * epsZ + pe * omega.unsqueeze(-2) * Q
    ea = torch.exp(a - a.amax(-1, keepdim=True))
    g = ea * (epsN + Uinf[..., None, None] * epsZ)
    D0 = (ea * lo).sum(-1)
    psi = g.sum(-1) / D0
    return psi / (ubar_scale.unsqueeze(-1) + 1e-6)


def certificate_loss(psi_rel: torch.Tensor, tau_ref: float = 0.01) -> torch.Tensor:
    return torch.log1p(psi_rel / tau_ref).mean()


def block_coherence(q: torch.Tensor, k: torch.Tensor, m: int, s: float, n_query: int = 64,
                    generator=None, eps: float = 1e-6) -> torch.Tensor:
    """Share of the logit variance that lies inside blocks, for a random subset of queries.

    For query q with logits z_j = s q.k_j:   W = sum_b sum_{j in b} (z_j - mean_b z)^2,
    T = sum_j (z_j - mean z)^2, and the ratio W / T is in [0, 1]. It is 0 when every block is
    constant in the query's direction (then eta_b = Q_b = 0 and the certificate vanishes) and does
    not change when all logits are scaled, so unlike Psi it gives no reward for switching attention
    off (all logits equal). Returns (..., n_query).
    """
    *lead, n, d = k.shape
    B = n // m
    idx = torch.randperm(n, generator=generator, device=q.device)[:n_query]
    z = s * torch.einsum('...qd,...nd->...qn', q[..., idx, :], k)
    zb = z.reshape(*z.shape[:-1], B, m)
    W = (zb - zb.mean(-1, keepdim=True)).pow(2).sum((-1, -2))
    T = (z - z.mean(-1, keepdim=True)).pow(2).sum(-1)
    return W / (T + eps)
