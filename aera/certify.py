"""Certificates: exponential sandwich, summary-only range bounds, coarse pass, selection.

Per query q and block b (scale s = 1/sqrt(d)):
    a_b = s q.c_b,  x_j = s q.Delta_j (sum_j x_j = 0),  Q_b = sum_j x_j^2 = s^2 q^T S_b q
    eta_b >= max_j |x_j|  from summaries only (ball / box / principal box)
Exponential sandwich (phi(t) = (e^t - 1 - t)/t^2 is increasing):
    m + phi(-eta) Q  <=  sum_j e^{x_j}  <=  m + phi(eta) Q
which certifies any block estimate zhat inside that interval, and the numerator
estimate nhat = ubar zhat + s C^T q with remainder <= phi(eta) omega Q.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .summaries import BlockSummaries

PHI_CLAMP = {torch.float64: 600.0, torch.float32: 60.0}


def phi(t: torch.Tensor) -> torch.Tensor:
    """(e^t - 1 - t)/t^2 with phi(0) = 1/2; increasing and convex on R."""
    lim = PHI_CLAMP.get(t.dtype, 60.0)
    t = t.clamp(max=lim)
    small = t.abs() < 1e-3
    ts = torch.where(small, torch.ones_like(t), t)
    big = (torch.expm1(ts) - ts) / ts ** 2
    ser = 0.5 + t / 6 + t ** 2 / 24 + t ** 3 / 120
    return torch.where(small, ser, big)


def _qmat(q: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """q: (..., nq, d), M: (..., B, d, k) -> (..., nq, B, k) = M_b^T q, as one matmul."""
    *lead, B, d, k = M.shape
    Mf = M.movedim(-2, -3).reshape(*lead, d, B * k)
    return (q @ Mf).reshape(*q.shape[:-1], B, k)


def range_bounds(q: torch.Tensor, summ: BlockSummaries, s: float, kinds=('ball', 'box', 'pca')):
    """Upper bounds on max_j |x_j| per (query, block), never touching individual keys.
    q: (..., nq, d). Returns dict of (..., nq, B) tensors plus 'eta' (the minimum)."""
    out = {}
    qn = q.norm(dim=-1)                                                     # (..., nq)
    if 'ball' in kinds:
        out['ball'] = s * qn.unsqueeze(-1) * summ.radius.unsqueeze(-2)
    if 'box' in kinds:
        out['box'] = s * torch.einsum('...qd,...bd->...qb', q.abs(), summ.box)
    Uq = _qmat(q, summ.U)                                                   # (..., nq, B, pr)
    if 'pca' in kinds:
        perp2 = (qn.unsqueeze(-1) ** 2 - (Uq ** 2).sum(-1)).clamp_min(0)
        perp = (perp2 + 1e-12 * qn.unsqueeze(-1) ** 2).sqrt()
        out['pca'] = s * ((Uq.abs() * summ.abox.unsqueeze(-3)).sum(-1) + perp * summ.rho_perp.unsqueeze(-2))
    vals = [out[k] for k in kinds]
    eta = vals[0]
    for v in vals[1:]:
        eta = torch.minimum(eta, v)
    out['eta'] = eta
    out['Uq'] = Uq
    out['qn'] = qn
    return out


@dataclass
class Coarse:
    a: torch.Tensor        # (..., nq, B) centroid scores
    shift: torch.Tensor    # (..., nq) max_b a_b, used for every exponent
    ea: torch.Tensor       # exp(a - shift)
    eta: torch.Tensor      # range bound
    zhat: torch.Tensor     # block estimate of e^{-a_b} Z_b
    epsZ: torch.Tensor
    epsN: torch.Tensor
    lo: torch.Tensor       # certified lower bound of e^{-a_b} Z_b
    g: torch.Tensor        # selection weight e^{a_b - shift} (epsN + Uinf epsZ)
    D0: torch.Tensor       # (..., nq) sum_b e^{a_b - shift} lo_b  <= Zhat for every refinement set
    Uinf: torch.Tensor     # (..., 1) broadcastable over nq
    # numerator estimate nhat_b = ubar_b zhat_b + s C_b^T q, kept factored (never (nq, B, dv) in memory)
    ubar: torch.Tensor     # (..., B, dv)
    s: float
    q: Optional[torch.Tensor] = None     # (..., nq, d)     full-rank C
    C: Optional[torch.Tensor] = None     # (..., B, d, dv)
    Cuq: Optional[torch.Tensor] = None   # (..., nq, B, r)  low-rank C: Cu^T q
    Cv: Optional[torch.Tensor] = None    # (..., B, r, dv)
    use_C: bool = True                   # False for the zero-order estimate

    def surrogate(self, refined: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Psi(E) = sum_{b not in E} g_b / D0 (an upper bound on the certificate)."""
        g = self.g if refined is None else self.g.masked_fill(refined, 0.0)
        return g.sum(-1) / self.D0

    def nhat_sum(self, w: torch.Tensor) -> torch.Tensor:
        """sum_b w_{q,b} nhat_{q,b}  -> (..., nq, dv), using matmuls only."""
        out = (w * self.zhat) @ self.ubar
        if not self.use_C:
            return out
        if self.Cuq is not None:
            *lead, nq, B, r = self.Cuq.shape
            wc = (w.unsqueeze(-1) * self.Cuq).reshape(*lead, nq, B * r)
            return out + self.s * (wc @ self.Cv.reshape(*self.Cv.shape[:-3], B * r, self.Cv.shape[-1]))
        *lead, B, d, dv = self.C.shape
        WC = (w @ self.C.reshape(*lead, B, d * dv)).reshape(*w.shape[:-1], d, dv)   # (..., nq, d, dv)
        return out + self.s * (self.q.unsqueeze(-2) @ WC).squeeze(-2)

    def nhat_blocks(self) -> torch.Tensor:
        """Materialised (..., nq, B, dv) block numerator estimates (tests and small problems only)."""
        n = self.zhat.unsqueeze(-1) * self.ubar.unsqueeze(-3)
        if not self.use_C:
            return n
        if self.Cuq is not None:
            return n + self.s * (self.Cuq.unsqueeze(-1) * self.Cv.unsqueeze(-4)).sum(-2)
        return n + self.s * _qmat(self.q, self.C)


def coarse_pass(q: torch.Tensor, summ: BlockSummaries, s: float, mode: str = 'T',
                cert_style: str = 'sandwich', range_kinds=('ball', 'box', 'pca'),
                eta_override: torch.Tensor = None) -> Coarse:
    """Estimates and certified radii for every (query, block) from summaries only.

    mode: 'T' Taylor-2 estimate (AERA-T), 'M' interval midpoint (AERA-M), '0' zero-order (centroid) estimate.
    cert_style: 'sandwich' (this work) or 'taylor' (Lagrange-remainder bound used in prior compensation work).
    eta_override: (..., nq, B) range bound to use instead of the summary bound (diagnostics only, e.g. the
        true within-block range max_j |s q.(k_j - c_b)|, which is still a valid bound but needs every key).
    """
    m = summ.m
    a = s * torch.einsum('...qd,...bd->...qb', q, summ.c)
    rb = range_bounds(q, summ, s, range_kinds)
    eta, Uq, qn = rb['eta'], rb['Uq'], rb['qn']
    if eta_override is not None:
        eta = eta_override
    s2 = s * s
    if summ.rank is None:
        Sq = _qmat(q, summ.S)                                                # (..., nq, B, d) = S_b q
        Qlo = (s2 * (Sq * q.unsqueeze(-2)).sum(-1)).clamp_min(0)
        Qhi = Qlo
        Cuq = None
        Cerr = torch.zeros_like(a)
    else:
        Qlo = s2 * (summ.lam.unsqueeze(-3) * Uq ** 2).sum(-1)
        Qhi = Qlo + s2 * summ.lam_tail.unsqueeze(-2) * qn.unsqueeze(-1) ** 2
        Cuq = _qmat(q, summ.Cu)
        Cerr = s * summ.C_tail.unsqueeze(-2) * qn.unsqueeze(-1)
    ubar_n = summ.ubar.norm(dim=-1).unsqueeze(-2)                            # (..., 1, B)
    omega = summ.omega.unsqueeze(-2)
    if cert_style == 'sandwich':
        pe, pme = phi(eta), phi(-eta)
        lo = m + pme * Qlo
        hi = m + pe * Qhi
        if mode == 'M':
            zhat = 0.5 * (lo + hi)
        elif mode == 'T':
            zhat = m + 0.5 * Qlo
        elif mode == '0':
            zhat = torch.full_like(a, float(m))
        else:
            raise ValueError(mode)
        epsZ = torch.maximum(hi - zhat, zhat - lo)
        rem_w = pe * omega * Qhi
    elif cert_style == 'taylor':
        ee = torch.exp(eta.clamp(max=PHI_CLAMP.get(eta.dtype, 60.0)))
        lo = torch.full_like(a, float(m))                                    # Jensen
        if mode == '0':
            zhat = torch.full_like(a, float(m))
            epsZ = 0.5 * ee * Qhi
        else:
            zhat = m + 0.5 * Qlo
            epsZ = (eta * ee / 6.0) * Qhi + 0.5 * (Qhi - Qlo)
        rem_w = 0.5 * ee * omega * Qhi
    else:
        raise ValueError(cert_style)
    if mode == '0':   # the dropped first-order term s C^T q enters the error
        if Cuq is None:
            Ctq_n = s * _qmat(q, summ.C).norm(dim=-1)
        else:             # rows of Cv are orthonormal, so ||Cv^T Cuq|| = ||Cuq||
            Ctq_n = s * Cuq.norm(dim=-1)
        epsN = ubar_n * epsZ + Ctq_n + Cerr + rem_w
    else:
        epsN = ubar_n * epsZ + rem_w + Cerr
    shift = a.amax(-1)
    ea = torch.exp(a - shift.unsqueeze(-1))
    Uinf = summ.Uinf.unsqueeze(-1).unsqueeze(-1)                             # (..., 1, 1)
    g = ea * (epsN + Uinf * epsZ)
    D0 = (ea * lo).sum(-1)
    return Coarse(a=a, shift=shift, ea=ea, eta=eta, zhat=zhat, epsZ=epsZ, epsN=epsN, lo=lo, g=g, D0=D0,
                  Uinf=Uinf.squeeze(-1), ubar=summ.ubar, s=s, use_C=(mode != '0'),
                  q=q if Cuq is None else None, C=summ.C if Cuq is None else None,
                  Cuq=Cuq, Cv=summ.Cv if Cuq is not None else None)


def _rank_positions(order: torch.Tensor) -> torch.Tensor:
    """inverse permutation along the last axis: pos[order[i]] = i."""
    pos = torch.empty_like(order)
    pos.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
    return pos


def select_by_tolerance(cp: Coarse, tau) -> tuple[torch.Tensor, torch.Tensor]:
    """Smallest R with Psi(top-R) <= tau; returns (refined mask (..., nq, B), R (..., nq)).
    tau: scalar or tensor broadcastable to (..., nq). Theorem: top-R by g is optimal for Psi."""
    g = cp.g
    sg, order = g.sort(-1, descending=True)
    tail = sg.flip(-1).cumsum(-1).flip(-1)                                   # tail[i] = sum sg[i:]
    tail = torch.cat([tail, torch.zeros_like(tail[..., :1])], -1)            # (..., nq, B+1)
    thr = torch.as_tensor(tau, dtype=g.dtype, device=g.device) * cp.D0      # (..., nq)
    ok = tail <= thr.unsqueeze(-1)
    R = ok.to(torch.int8).argmax(-1)                                         # first index where ok
    pos = _rank_positions(order)
    refined = pos < R.unsqueeze(-1)
    return refined, R


def select_top(weight: torch.Tensor, R: int) -> torch.Tensor:
    """Mask of the R largest entries of weight along the last axis."""
    if R <= 0:
        return torch.zeros_like(weight, dtype=torch.bool)
    idx = weight.topk(min(R, weight.shape[-1]), dim=-1).indices
    mask = torch.zeros_like(weight, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask


def exact_block_sums(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, summ: BlockSummaries,
                     s: float, shift: torch.Tensor):
    """Exact per-block Z_b and N_b (centred values) with the coarse shift. Dense: for evaluation."""
    z = s * torch.einsum('...qd,...nd->...qn', q, K) - shift.unsqueeze(-1)
    e = torch.exp(z)
    lead = e.shape[:-1]
    e = e.reshape(*lead, summ.B, summ.m)
    U = (V - summ.mu.unsqueeze(-2)).reshape(*V.shape[:-2], summ.B, summ.m, summ.dv)
    Zex = e.sum(-1)
    Nex = torch.einsum('...qbm,...bmv->...qbv', e, U)
    return Zex, Nex


def combine(cp: Coarse, refined: torch.Tensor, Zex: torch.Tensor, Nex: torch.Tensor, mu: torch.Tensor):
    """AERA output and a-posteriori certificate for a given refined set.
    Returns out (..., nq, dv), cert (..., nq), Zhat (..., nq)."""
    ea = cp.ea
    approx = ~refined
    wa = ea * approx
    Zh = torch.where(refined, Zex, ea * cp.zhat).sum(-1)
    Nh = (Nex * refined.unsqueeze(-1)).sum(-2) + cp.nhat_sum(wa.to(ea.dtype))
    EZ = (ea * cp.epsZ * approx).sum(-1)
    EN = (ea * cp.epsN * approx).sum(-1)
    cert = (EN + cp.Uinf * EZ) / Zh
    out = mu.unsqueeze(-2) + Nh / Zh.unsqueeze(-1)
    return out, cert, Zh
