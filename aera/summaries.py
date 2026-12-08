"""Block summaries: everything AERA stores about a block of keys and values.

Shapes follow the convention  K: (..., n, d), V: (..., n, dv)  where the leading
dimensions are (batch, heads) or empty. Tokens must already be in block order:
block b holds rows b*m .. (b+1)*m-1 (see aera.layout for 2-D windows).

For one block b with keys k_j and centred values u_j = v_j - mu:
    c_b      = mean_j k_j                      Delta_j = k_j - c_b
    ubar_b   = mean_j u_j                      w_j     = u_j - ubar_b
    S_b      = sum_j Delta_j Delta_j^T         (d x d)   second moment of keys
    C_b      = sum_j Delta_j w_j^T             (d x dv)  key/value cross moment
    radius_b = max_j ||Delta_j||               box_b   = max_j |Delta_j| (per coordinate)
    omega_b  = max_j ||w_j||                   Uinf    = max_j ||u_j|| (whole context)
Optional rank-r storage keeps the top-r eigenpairs of S_b and the top-r singular
triplets of C_b, plus the first discarded eigen/singular value so that the
truncation itself is certified.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class BlockSummaries:
    m: int
    B: int
    d: int
    dv: int
    rank: Optional[int]          # None = full S_b and C_b
    mu: torch.Tensor             # (..., dv)
    c: torch.Tensor              # (..., B, d)
    ubar: torch.Tensor           # (..., B, dv)
    radius: torch.Tensor         # (..., B)
    box: torch.Tensor            # (..., B, d)
    omega: torch.Tensor          # (..., B)
    Uinf: torch.Tensor           # (...,)
    # principal-box range descriptors (always present, rank pr)
    U: torch.Tensor              # (..., B, d, pr) eigenvectors of S_b
    lam: torch.Tensor            # (..., B, pr)
    lam_tail: torch.Tensor       # (..., B) first discarded eigenvalue (0 if none)
    abox: torch.Tensor           # (..., B, pr)
    rho_perp: torch.Tensor       # (..., B)
    # full moments (rank None) or low-rank factors
    S: Optional[torch.Tensor] = None      # (..., B, d, d)
    C: Optional[torch.Tensor] = None      # (..., B, d, dv)
    Cu: Optional[torch.Tensor] = None     # (..., B, d, r)  left singular vectors * singular values
    Cv: Optional[torch.Tensor] = None     # (..., B, r, dv)
    C_tail: Optional[torch.Tensor] = None  # (..., B)
    extra: dict = field(default_factory=dict)

    def nbytes(self) -> int:
        """Memory used by what a deployment would store (excludes nothing; upper bound)."""
        tot = 0
        for v in self.__dict__.values():
            if isinstance(v, torch.Tensor):
                tot += v.numel() * v.element_size()
        return tot


def build_summaries(K: torch.Tensor, V: torch.Tensor, m: int, rank: Optional[int] = None,
                    pca_rank: int = 4, mu: Optional[torch.Tensor] = None,
                    with_range: bool = True) -> BlockSummaries:
    """Compute block summaries. Cost O(n d (d + dv)) once per key set.

    rank:     None stores S_b and C_b in full; an int r stores rank-r factors.
    pca_rank: rank of the principal-box range bound when rank is None.
    """
    *lead, n, d = K.shape
    dv = V.shape[-1]
    B = n // m
    if B * m != n:
        raise ValueError(f"n={n} is not a multiple of block size m={m}")
    if mu is None:
        mu = V.mean(-2)
    Kb = K.reshape(*lead, B, m, d)
    Ub = (V - mu.unsqueeze(-2)).reshape(*lead, B, m, dv)
    c = Kb.mean(-2)
    D = Kb - c.unsqueeze(-2)
    ubar = Ub.mean(-2)
    W = Ub - ubar.unsqueeze(-2)
    S = torch.einsum('...mi,...mj->...ij', D, D)
    C = torch.einsum('...mi,...mj->...ij', D, W)
    radius = D.norm(dim=-1).amax(-1)
    box = D.abs().amax(-2)
    omega = W.norm(dim=-1).amax(-1)
    Uinf = Ub.norm(dim=-1).flatten(-2).amax(-1)

    pr = rank if rank is not None else min(pca_rank, d)
    pr = min(pr, d)
    evals, evecs = torch.linalg.eigh(S)                      # ascending
    evals = evals.flip(-1).clamp_min(0)
    evecs = evecs.flip(-1)
    U = evecs[..., :pr]
    lam = evals[..., :pr]
    lam_tail = evals[..., pr] if pr < d else torch.zeros_like(evals[..., 0])
    alpha = torch.einsum('...md,...dr->...mr', D, U)
    abox = alpha.abs().amax(-2)
    resid = D - torch.einsum('...mr,...dr->...md', alpha, U)
    rho_perp = resid.norm(dim=-1).amax(-1)

    out = BlockSummaries(m=m, B=B, d=d, dv=dv, rank=rank, mu=mu, c=c, ubar=ubar, radius=radius,
                         box=box, omega=omega, Uinf=Uinf, U=U, lam=lam, lam_tail=lam_tail,
                         abox=abox, rho_perp=rho_perp)
    if rank is None:
        out.S, out.C = S, C
    else:
        Uc, sc, Vh = torch.linalg.svd(C, full_matrices=False)
        r = min(rank, sc.shape[-1])
        out.Cu = Uc[..., :r] * sc[..., None, :r]
        out.Cv = Vh[..., :r, :]
        out.C_tail = sc[..., r] if r < sc.shape[-1] else torch.zeros_like(sc[..., 0])
    return out


def stored_floats_per_block(d: int, dv: int, rank: Optional[int], pca_rank: int = 4) -> int:
    """Numbers a deployment must keep per block (for memory accounting)."""
    base = d + dv + 1 + d + 1            # c, ubar, radius, box, omega
    pr = rank if rank is not None else pca_rank
    base += d * pr + pr + 1 + pr + 1     # U, lam, lam_tail, abox, rho_perp
    if rank is None:
        base += d * d + d * dv
    else:
        base += rank * (d + dv) + 1      # Cu, Cv, C_tail (U shared with range basis in accounting)
    return base
