"""CertViT: a small vision transformer whose last attention layer can be served by AERA with a
certified decision.

Layout: conv stem (receptive field 5x5) -> tokens in Morton order (+ learned positions)
-> (depth-1) pre-LN transformer blocks -> final pre-LN attention block (no MLP)
-> mean pool -> BatchNorm1d -> Linear.
Everything after the final attention is affine at inference, so a certified bound on each
attention output becomes an exact bound on every logit difference (see aera.decision).
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layout import morton_permutation
from .regularizer import block_coherence, certificate_surrogate


class MHA(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.reg_m: Optional[int] = None      # block size used by the certificate regulariser
        self.reg_queries = 64
        self.reg_value: Optional[torch.Tensor] = None   # Psi_rel of sampled queries (certificate loss)
        self.coh_value: Optional[torch.Tensor] = None   # within-block share of logit variance
        self.backend: Optional[Callable] = None   # (q, k, v) -> o ; None = exact SDPA
        self.capture: Optional[dict] = None

    def split(self, x):
        Bi, n, _ = x.shape
        qkv = self.qkv(x).reshape(Bi, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def merge(self, o):
        Bi, H, n, dh = o.shape
        return o.transpose(1, 2).reshape(Bi, n, H * dh)

    def attend(self, q, k, v):
        if self.training and self.reg_m:
            self.reg_value = certificate_surrogate(q, k, v, self.reg_m, 1.0 / math.sqrt(self.dh),
                                                   n_query=self.reg_queries)
            self.coh_value = block_coherence(q, k, self.reg_m, 1.0 / math.sqrt(self.dh), n_query=self.reg_queries)
        if self.capture is not None:
            self.capture['q'], self.capture['k'], self.capture['v'] = q.detach(), k.detach(), v.detach()
        if self.backend is not None:
            return self.backend(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)

    def forward(self, x):
        q, k, v = self.split(x)
        return self.proj(self.merge(self.attend(q, k, v)))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=2):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = MHA(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class CertViT(nn.Module):
    def __init__(self, img: int = 32, in_ch: int = 1, dim: int = 64, heads: int = 4, depth: int = 2,
                 mlp_ratio: int = 2, n_classes: int = 10, stem_ch: int = 32):
        super().__init__()
        self.img, self.dim, self.heads = img, dim, heads
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, stem_ch, 3, padding=1), nn.BatchNorm2d(stem_ch), nn.GELU(),
            nn.Conv2d(stem_ch, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.GELU())
        self.register_buffer('perm', morton_permutation(img, img), persistent=False)
        self.pos = nn.Parameter(torch.randn(1, img * img, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth - 1)])
        self.final_norm = nn.LayerNorm(dim)
        self.final_attn = MHA(dim, heads)
        self.pool_bn = nn.BatchNorm1d(dim)
        self.fc = nn.Linear(dim, n_classes)

    # ---- pieces used by certified inference
    def tokens(self, x):
        f = self.stem(x).flatten(2).transpose(1, 2)
        return f[:, self.perm] + self.pos

    def trunk(self, x):
        t = self.tokens(x)
        for blk in self.blocks:
            t = blk(t)
        return t

    def final_qkv(self, t):
        return self.final_attn.split(self.final_norm(t))

    def head(self, t, o):
        h = t + self.final_attn.proj(self.final_attn.merge(o))
        return self.fc(self.pool_bn(h.mean(1)))

    def forward(self, x):
        t = self.trunk(x)
        q, k, v = self.final_qkv(t)
        o = self.final_attn.attend(q, k, v)
        return self.head(t, o)

    def attn_modules(self):
        return [b.attn for b in self.blocks] + [self.final_attn]

    def set_regulariser(self, m: Optional[int], n_query: int = 64):
        for a in self.attn_modules():
            a.reg_m, a.reg_queries = m, n_query

    def reg_loss(self, tau_ref: float = 0.01):
        vals = [a.reg_value for a in self.attn_modules() if a.reg_value is not None]
        if not vals:
            return torch.zeros(())
        return torch.stack([torch.log1p(v / tau_ref).mean() for v in vals]).mean()

    def coherence_loss(self):
        vals = [a.coh_value for a in self.attn_modules() if a.coh_value is not None]
        if not vals:
            return torch.zeros(())
        return torch.stack([v.mean() for v in vals]).mean()

    # ---- affine head in float64 for the decision certificate
    @torch.no_grad()
    def affine_head(self):
        """Returns (A, Wo, bo, shift) in float64 with logits = A @ mean_t(t + Wo o_t + bo) + shift."""
        bn = self.pool_bn
        scale = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
        A = self.fc.weight.double() * scale.unsqueeze(0)
        shift = self.fc.bias.double() + self.fc.weight.double() @ (bn.bias.double() - scale * bn.running_mean.double())
        return A, self.final_attn.proj.weight.double(), self.final_attn.proj.bias.double(), shift

    @torch.no_grad()
    def head_sensitivity(self):
        """L[c, k, h] = || (A_c - A_k) Wo^h ||_2 : logit-difference change per unit of
        mean attention-output error in head h."""
        A, Wo, _, _ = self.affine_head()
        H, dh = self.heads, self.dim // self.heads
        AW = A @ Wo                                          # (C, dim)
        diff = AW.unsqueeze(1) - AW.unsqueeze(0)             # (C, C, dim)
        return diff.reshape(*diff.shape[:2], H, dh).norm(dim=-1)

    @torch.no_grad()
    def logits64(self, t, o):
        """Exact float64 evaluation of the affine head. t: (Bi, n, dim), o: (Bi, H, n, dh)."""
        A, Wo, bo, shift = self.affine_head()
        om = self.final_attn.merge(o.double())
        h = t.double() + om @ Wo.T + bo
        return h.mean(1) @ A.T + shift
