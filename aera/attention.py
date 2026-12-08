"""High-level AERA attention, baselines, cost model and a fast single-query decode path."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from .certify import (Coarse, coarse_pass, combine, exact_block_sums, range_bounds, select_by_tolerance,
                      select_top)
from .summaries import BlockSummaries, build_summaries


# ----------------------------------------------------------------------------- cost model
def coarse_macs_per_block(d: int, dv: int, rank: Optional[int], pr: int = 4) -> int:
    """Multiply-adds per (query, block) for the coarse pass."""
    macs = d + d                    # a_b = q.c_b, box bound |q|.box_b
    p = rank if rank is not None else pr
    macs += p * d + 3 * p           # U^T q, principal box, perp, low-rank Q
    if rank is None:
        macs += d * d + d + d * dv  # q^T S q, C^T q
    else:
        macs += rank * d + rank * dv  # Cu^T q, Cv
    macs += 2 * dv                  # nhat = ubar zhat + Ctq, accumulation
    return macs


def exact_macs(n: int, d: int, dv: int) -> int:
    return n * (d + dv)


def aera_cost_ratio(R_mean: float, n: int, m: int, d: int, dv: int, rank: Optional[int], pr: int = 4) -> float:
    """(coarse + refinement) MACs divided by exact attention MACs, per query."""
    B = n // m
    return (B * coarse_macs_per_block(d, dv, rank, pr) + R_mean * m * (d + dv)) / exact_macs(n, d, dv)


# ----------------------------------------------------------------------------- dense evaluation API
@dataclass
class AERAResult:
    out: torch.Tensor          # (..., nq, dv)
    cert: torch.Tensor         # (..., nq) certified bound on ||out - exact||
    refined: torch.Tensor      # (..., nq, B) bool
    R: torch.Tensor            # (..., nq)
    fallback: torch.Tensor     # (..., nq) bool
    exact: Optional[torch.Tensor] = None
    coarse: Optional[Coarse] = None


def exact_attention(q, K, V, s):
    z = s * torch.einsum('...qd,...nd->...qn', q, K)
    p = torch.softmax(z, -1)
    return torch.einsum('...qn,...nv->...qv', p, V)


def aera_attention(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, summ: BlockSummaries, s: float,
                   tau=None, budget: Optional[int] = None, mode: str = 'T', cert_style: str = 'sandwich',
                   r_max: Optional[int] = None, select: str = 'cert', keep_coarse: bool = False) -> AERAResult:
    """AERA for a batch of queries (dense evaluation path: computes exact block sums for the
    error report; the cost model counts only what the algorithm would read).

    tau:    absolute tolerance on ||out - exact|| (scalar or (..., nq)); budget: fixed number of blocks.
    select: 'cert' = top blocks by certified weight g_b (optimal for the surrogate);
            'quest' = top blocks by the Quest-style score upper bound a_b + eta_b (ablation).
    r_max:  fallback threshold; queries needing more than r_max blocks are computed exactly.
    """
    cp = coarse_pass(q, summ, s, mode=mode, cert_style=cert_style)
    if tau is not None:
        refined, R = select_by_tolerance(cp, tau)
    elif budget is not None:
        w = cp.g if select == 'cert' else cp.a + cp.eta
        refined = select_top(w, budget)
        R = refined.sum(-1)
    else:
        raise ValueError('give tau or budget')
    Zex, Nex = exact_block_sums(q, K, V, summ, s, cp.shift)
    out, cert, _ = combine(cp, refined, Zex, Nex, summ.mu)
    exact = summ.mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
    fallback = torch.zeros_like(R, dtype=torch.bool)
    if r_max is not None:
        fallback = R > r_max
        out = torch.where(fallback.unsqueeze(-1), exact, out)
        cert = torch.where(fallback, torch.zeros_like(cert), cert)
        R = torch.where(fallback, torch.full_like(R, summ.B), R)
        refined = refined | fallback.unsqueeze(-1)
    return AERAResult(out=out, cert=cert, refined=refined, R=R, fallback=fallback, exact=exact,
                      coarse=cp if keep_coarse else None)


def topk_block_attention(q, K, V, summ: BlockSummaries, s: float, budget: int):
    """Quest-style baseline: keep the R blocks with the largest score upper bound, drop the rest."""
    a = s * torch.einsum('...qd,...bd->...qb', q, summ.c)
    eta = range_bounds(q, summ, s, ('box',))['eta']
    keep = select_top(a + eta, budget)
    shift = a.amax(-1)
    Zex, Nex = exact_block_sums(q, K, V, summ, s, shift)
    Z = (Zex * keep).sum(-1)
    N = (Nex * keep.unsqueeze(-1)).sum(-2)
    return summ.mu.unsqueeze(-2) + N / Z.unsqueeze(-1), keep


def zero_order_attention(q, K, V, summ: BlockSummaries, s: float, budget: int):
    """PISA / clustered-attention style baseline: exact top-R blocks (score upper bound),
    every other block replaced by its centroid term e^{a_b} m (and e^{a_b} m ubar_b)."""
    a = s * torch.einsum('...qd,...bd->...qb', q, summ.c)
    eta = range_bounds(q, summ, s, ('box',))['eta']
    keep = select_top(a + eta, budget)
    shift = a.amax(-1)
    ea = torch.exp(a - shift.unsqueeze(-1))
    Zex, Nex = exact_block_sums(q, K, V, summ, s, shift)
    Z = torch.where(keep, Zex, ea * summ.m).sum(-1)
    N = torch.where(keep.unsqueeze(-1), Nex, (ea * summ.m).unsqueeze(-1) * summ.ubar.unsqueeze(-3)).sum(-2)
    return summ.mu.unsqueeze(-2) + N / Z.unsqueeze(-1), keep


# ----------------------------------------------------------------------------- fast decode path
class DecodeIndex:
    """Packed float32 summaries for one head and one key set, laid out so the whole coarse pass is
    four matrix-vector products plus O(B r) elementwise work. Intended for wall-clock measurement of
    single-query decoding over long contexts (the KV-cache setting)."""

    def __init__(self, K: torch.Tensor, V: torch.Tensor, m: int, rank: int = 4, dtype=torch.float32,
                 dense_switch: float = 0.5):
        self.dense_switch = dense_switch
        summ = build_summaries(K.double(), V.double(), m, rank=rank)
        self.m, self.B, self.d, self.dv, self.r = m, summ.B, K.shape[-1], V.shape[-1], rank
        B, r = self.B, rank
        # rows: c_b (1), U_b^T (r), Cu_b^T (r)  -> one matvec gives a_b, U^T q, Cu^T q
        Ut = summ.U.transpose(-1, -2)            # (B, r, d)
        Cut = summ.Cu.transpose(-1, -2)          # (B, r, d)
        self.M = torch.cat([summ.c.unsqueeze(1), Ut, Cut], 1).reshape(B * (1 + 2 * r), self.d).to(dtype).contiguous()
        self.box = summ.box.to(dtype).contiguous()
        self.lam = summ.lam.to(dtype)
        self.lam_tail = summ.lam_tail.to(dtype)
        self.abox = summ.abox.to(dtype)
        self.rho_perp = summ.rho_perp.to(dtype)
        self.radius = summ.radius.to(dtype)
        self.Cv = summ.Cv.to(dtype).contiguous()  # (B, r, dv)
        self.Cv_flat = self.Cv.view(B * r, self.dv)
        self.C_tail = summ.C_tail.to(dtype)
        self.ubar = summ.ubar.to(dtype)
        self.ubar_n = summ.ubar.norm(dim=-1).to(dtype)
        self.omega = summ.omega.to(dtype)
        self.Uinf = float(summ.Uinf)
        self.mu = summ.mu.to(dtype)
        self.Kb = K.to(dtype).reshape(B, m, self.d).contiguous()
        self.Ub = (V.to(dtype) - self.mu).reshape(B, m, self.dv).contiguous()
        self.nbytes_summ = sum(t.numel() * t.element_size() for t in
                               [self.M, self.box, self.lam, self.lam_tail, self.abox, self.rho_perp, self.radius,
                                self.Cv, self.C_tail, self.ubar, self.ubar_n, self.omega])

    @torch.no_grad()
    def query(self, q: torch.Tensor, tau: float, s: Optional[float] = None, mode: str = 'T'):
        """Certified attention for one query vector q (d,). Returns (out, cert, R)."""
        from .certify import phi
        B, r, m = self.B, self.r, self.m
        s = s if s is not None else 1.0 / math.sqrt(self.d)
        P = (self.M @ q).view(B, 1 + 2 * r)
        a = s * P[:, 0]
        Uq = P[:, 1:1 + r]
        Cuq = P[:, 1 + r:]
        qn = q.norm()
        eta = torch.minimum(s * qn * self.radius, s * (self.box @ q.abs()))
        perp = (qn * qn - (Uq * Uq).sum(1)).clamp_min(0).sqrt()
        eta = torch.minimum(eta, s * ((Uq.abs() * self.abox).sum(1) + perp * self.rho_perp))
        s2 = s * s
        Qlo = s2 * (self.lam * Uq * Uq).sum(1)
        Qhi = Qlo + s2 * self.lam_tail * qn * qn
        pe = phi(eta)
        lo = m + phi(-eta) * Qlo
        hi = m + pe * Qhi
        zhat = 0.5 * (lo + hi) if mode == 'M' else m + 0.5 * Qlo
        epsZ = torch.maximum(hi - zhat, zhat - lo)
        epsN = self.ubar_n * epsZ + pe * self.omega * Qhi + s * self.C_tail * qn
        shift = a.max()
        ea = torch.exp(a - shift)
        g = ea * (epsN + self.Uinf * epsZ)
        D0 = (ea * lo).sum()
        sg, order = g.sort(descending=True)
        tail = sg.flip(0).cumsum(0).flip(0)
        need = torch.nonzero(tail <= tau * D0)
        R = int(need[0]) if need.numel() else B
        if R > self.dense_switch * B:
            # gathering most blocks costs more than one dense pass: answer exactly (certificate 0)
            K = self.Kb.view(B * m, self.d)
            e = torch.exp(s * (K @ q) - shift)
            out = self.mu + (e @ self.Ub.view(B * m, self.dv)) / e.sum()
            return out, 0.0, B
        # approximated blocks: weights with the refined blocks zeroed, so every sum is one matvec over
        # the packed summaries (no gather of the summaries of the approximated blocks)
        w = ea.clone()
        sel = order[:R]
        if R:
            w[sel] = 0
        wz = w * zhat
        Zh = wz.sum()
        Nh = wz @ self.ubar + s * ((w.unsqueeze(1) * Cuq).reshape(-1) @ self.Cv_flat)
        EZ = w @ epsZ
        EN = w @ epsN
        if R:
            Kr = self.Kb[sel].reshape(R * m, self.d)
            Ur = self.Ub[sel].reshape(R * m, self.dv)
            e = torch.exp(s * (Kr @ q) - shift)
            Zh = Zh + e.sum()
            Nh = Nh + e @ Ur
        out = self.mu + Nh / Zh
        cert = (EN + self.Uinf * EZ) / Zh
        return out, float(cert), R


def exact_decode(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, s: Optional[float] = None):
    s = s if s is not None else 1.0 / math.sqrt(K.shape[-1])
    p = torch.softmax(s * (K @ q), 0)
    return p @ V
