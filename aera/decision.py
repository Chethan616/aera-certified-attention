"""Decision-level certification: refine only as much attention as is needed to PROVE that the
classifier's decision equals the decision of the same network with exact attention.

Model: logits = A mean_t(t_t + Wo o_t + bo) + shift (CertViT's head is affine at inference).
If ||o_hat_{t,h} - o_{t,h}|| <= cert_{t,h}, then for every class pair (c, k)
    |(y_hat_c - y_hat_k) - (y_c - y_k)|  <=  sum_h L[c,k,h] * mean_t cert_{t,h}
with L[c,k,h] = ||(A_c - A_k) Wo^h||. The decision is certified when that bound is smaller than
the AERA margin for every k != top.

Global allocation: cert_{t,h} <= sum_{b unrefined} g_{t,h,b} / D0_{t,h}, so the decision bound is
upper-bounded by a SUM over (query, head, block) items with nonnegative weights
    pi_{t,h,b} = w_h * g_{t,h,b} / (n D0_{t,h}),   w_h = max_{k != top} L[top,k,h] / margin_k.
Because this sum is modular, refining the items with the largest pi is optimal for any number of
refinements: one global sort across all queries and heads (Theorem in the v1 report).
Margins move as blocks are refined, so the target is halved until the a-posteriori check passes;
the refined set only grows, so no work is repeated. Exact attention is the last resort.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .certify import Coarse, combine, select_by_tolerance


@dataclass
class DecisionResult:
    pred: torch.Tensor          # (Bi,) AERA prediction
    exact_pred: torch.Tensor    # (Bi,)
    certified: torch.Tensor     # (Bi,) bool (certificate passed before exact fallback)
    refined_frac: torch.Tensor  # (Bi,) fraction of (query, head, block) items read exactly
    iters: torch.Tensor         # (Bi,)
    sound: torch.Tensor         # (Bi,) bool: true logit-difference error <= bound for all pairs
    max_ratio: torch.Tensor     # (Bi,) max over pairs of true error / bound
    refined: torch.Tensor       # (Bi, H, n, B) final refined set
    coarse_certified: torch.Tensor  # (Bi,) certified with zero refinement


def _pair_bound(L: torch.Tensor, top: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    """bound[i, k] = sum_h L[top_i, k, h] E[i, h]."""
    return (L[top] * E.unsqueeze(1)).sum(-1)


def certify_decisions(model, t: torch.Tensor, cp: Coarse, Zex: torch.Tensor, Nex: torch.Tensor,
                      mu: torch.Tensor, policy: str = 'global', max_iter: int = 16,
                      start_target: float = 1.0) -> DecisionResult:
    """t: trunk tokens (Bi, n, dim); cp, Zex, Nex: coarse pass and exact block sums of the final
    attention layer with leading dims (Bi, H) and query dim n; mu: (Bi, H, dv).
    policy: 'global' (one sort over all (query, head, block) items) or 'uniform' (same per-query
    tolerance for every query, derived from the margin)."""
    Bi, H, n, B = cp.g.shape
    L = model.head_sensitivity()                                      # (C, C, H)
    C = L.shape[0]
    psi = cp.g / cp.D0.unsqueeze(-1)                                  # (Bi, H, n, B)
    refined = torch.zeros_like(psi, dtype=torch.bool)
    o_ex = mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
    y_ex = model.logits64(t, o_ex)
    exact_pred = y_ex.argmax(1)
    done = torch.zeros(Bi, dtype=torch.bool)
    certified = torch.zeros(Bi, dtype=torch.bool)
    coarse_cert = torch.zeros(Bi, dtype=torch.bool)
    iters = torch.zeros(Bi, dtype=torch.long)
    eye = torch.eye(C, dtype=torch.bool)
    for it in range(max_iter + 1):
        out, cert, _ = combine(cp, refined, Zex, Nex, mu)
        y = model.logits64(t, out)
        top = y.argmax(1)
        margin = y.gather(1, top[:, None]) - y                         # (Bi, C) >= 0
        E = cert.mean(-1)                                             # (Bi, H)
        bound = _pair_bound(L, top, E)                                # (Bi, C)
        ok = (bound < margin) | eye[top]
        now = ok.all(1) & ~done
        if it == 0:
            coarse_cert = now.clone()
        certified |= now
        iters[now] = it
        done |= now
        if done.all() or it == max_iter:
            break
        act = ~done
        target = start_target * (0.5 ** it)
        if policy == 'global':
            Lt = L[top]                                               # (Bi, C, H)
            ratio = Lt / margin.clamp_min(1e-300).unsqueeze(-1)
            ratio = ratio.masked_fill(eye[top].unsqueeze(-1), 0.0)
            w = ratio.amax(1)                                         # (Bi, H)
            pi = (w[:, :, None, None] * psi / n).masked_fill(refined, 0.0)
            flat = pi.reshape(Bi, -1)
            sv, order = flat.sort(1, descending=True)
            tail = sv.flip(1).cumsum(1).flip(1)
            tail = torch.cat([tail, torch.zeros_like(tail[:, :1])], 1)
            R = (tail <= target).to(torch.int8).argmax(1)             # items to add
            pos = torch.empty_like(order)
            pos.scatter_(1, order, torch.arange(order.shape[1]).expand_as(order))
            new = (pos < R[:, None]).reshape(Bi, H, n, B)
        elif policy == 'uniform':
            Lsum = L[top].sum(-1)                                     # (Bi, C)
            tau_img = (margin / Lsum.clamp_min(1e-300)).masked_fill(eye[top], float('inf')).amin(1) * target
            new, _ = select_by_tolerance(cp, tau_img.view(Bi, 1, 1))
        else:
            raise ValueError(policy)
        refined = refined | (new & act.view(Bi, 1, 1, 1))
    # exact fallback for anything still uncertified
    left = ~done
    if left.any():
        refined[left] = True
        iters[left] = max_iter + 1
    out, cert, _ = combine(cp, refined, Zex, Nex, mu)
    y = model.logits64(t, out)
    top = y.argmax(1)
    E = cert.mean(-1)
    # soundness audit over ALL class pairs
    Lb = (L.unsqueeze(0) * E[:, None, None, :]).sum(-1)               # (Bi, C, C)
    d_hat = y.unsqueeze(2) - y.unsqueeze(1)
    d_ex = y_ex.unsqueeze(2) - y_ex.unsqueeze(1)
    err = (d_hat - d_ex).abs()
    sound = (err <= Lb * (1 + 1e-9) + 1e-9).flatten(1).all(1)
    ratio = (err / Lb.clamp_min(1e-300)).masked_fill(Lb == 0, 0.0).flatten(1).amax(1)
    return DecisionResult(pred=top, exact_pred=exact_pred, certified=certified,
                          refined_frac=refined.float().flatten(1).mean(1), iters=iters, sound=sound,
                          max_ratio=ratio, refined=refined, coarse_certified=coarse_cert)
