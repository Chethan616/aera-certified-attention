"""Unit tests for AERA v1. Run: python -m pytest -q tests"""
import itertools
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from aera import (DecodeIndex, aera_attention, build_summaries, coarse_pass, combine,  # noqa: E402
                  exact_attention, exact_block_sums, morton_permutation, phi, select_by_tolerance)
from aera.decision import certify_decisions  # noqa: E402
from aera.model import CertViT  # noqa: E402
from aera.regularizer import certificate_surrogate  # noqa: E402

torch.set_default_dtype(torch.float64)


def _random_blocks(trials, m, d, dv, gen):
    spread = 10 ** (torch.rand(trials, 1, 1, generator=gen) * 1.8 - 1.5)
    temp = 10 ** (torch.rand(trials, 1, 1, generator=gen) * 0.8 - 0.3)
    aniso = 0.2 + 1.3 * torch.rand(trials, 1, d, generator=gen)
    K = torch.randn(trials, 1, d, generator=gen) * temp + spread * aniso * torch.randn(trials, m, d, generator=gen)
    V = torch.randn(trials, 1, dv, generator=gen) + torch.rand(trials, 1, 1, generator=gen) * torch.randn(trials, m, dv, generator=gen)
    q = torch.randn(trials, 1, d, generator=gen) * temp
    return q, K, V


def test_phi_properties():
    t = torch.linspace(-30, 30, 2001)
    p = phi(t)
    assert torch.all(p > 0)
    assert torch.all(p[1:] >= p[:-1])
    ref = (torch.expm1(t[t.abs() > 0.1]) - t[t.abs() > 0.1]) / t[t.abs() > 0.1] ** 2
    assert torch.allclose(p[t.abs() > 0.1], ref)
    assert abs(phi(torch.tensor(0.0)).item() - 0.5) < 1e-12


@pytest.mark.parametrize('mode,style,rank', [(m, s, r) for m in ('T', 'M', '0') for s in ('sandwich', 'taylor')
                                             for r in (None, 4)])
def test_block_bounds_sound(mode, style, rank):
    gen = torch.Generator().manual_seed(1)
    m, d, dv = 32, 16, 8
    q, K, V = _random_blocks(4000, m, d, dv, gen)
    s = 1 / math.sqrt(d)
    summ = build_summaries(K, V, m, rank=rank, mu=torch.zeros(4000, dv))
    cp = coarse_pass(q, summ, s, mode=mode, cert_style=style)
    x = s * torch.einsum('tqd,tnd->tqn', q, K - summ.c)        # x_j = s q.Delta_j
    Zt = torch.exp(x).sum(-1).squeeze(-1)                       # e^{-a} Z
    Nt = torch.einsum('tqn,tnv->tqv', torch.exp(x), V).squeeze(1)
    zhat, epsZ = cp.zhat.squeeze(-1).squeeze(-1), cp.epsZ.squeeze(-1).squeeze(-1)
    nhat, epsN = cp.nhat_blocks()[:, 0, 0], cp.epsN.squeeze(-1).squeeze(-1)
    assert torch.all((Zt - zhat).abs() <= epsZ * (1 + 1e-9) + 1e-9)
    assert torch.all((Nt - nhat).norm(dim=-1) <= epsN * (1 + 1e-9) + 1e-9)
    assert torch.all(cp.lo.squeeze() <= Zt * (1 + 1e-12))


def test_range_bound_valid():
    gen = torch.Generator().manual_seed(2)
    q, K, V = _random_blocks(2000, 32, 16, 8, gen)
    summ = build_summaries(K, V, 32, rank=None)
    from aera import range_bounds
    s = 0.25
    rb = range_bounds(q, summ, s)
    true = (s * torch.einsum('tqd,tnd->tqn', q, K - summ.c)).abs().amax(-1).squeeze()
    for k in ('ball', 'box', 'pca', 'eta'):
        assert torch.all(rb[k].squeeze() >= true * (1 - 1e-12)), k


@pytest.mark.parametrize('kind', ['gaussian', 'clustered'])
@pytest.mark.parametrize('rank', [None, 4])
def test_output_certificate_sound(kind, rank):
    gen = torch.Generator().manual_seed(3)
    n, m, d, dv, H = 1024, 32, 16, 16, 2
    if kind == 'gaussian':
        K = torch.randn(H, n, d, generator=gen) * 1.5
        V = torch.randn(H, n, dv, generator=gen)
        q = torch.randn(H, 64, d, generator=gen) * 1.5
    else:
        cen = torch.randn(H, n // m, 1, d, generator=gen) * 2
        K = (cen + 0.3 * torch.randn(H, n // m, m, d, generator=gen)).reshape(H, n, d)
        V = (torch.randn(H, n // m, 1, dv, generator=gen) + 0.3 * torch.randn(H, n // m, m, dv, generator=gen)).reshape(H, n, dv)
        q = cen.reshape(H, -1, d)[:, torch.randint(0, n // m, (64,), generator=gen)] + 0.5 * torch.randn(H, 64, d, generator=gen)
    s = 1 / math.sqrt(d)
    summ = build_summaries(K, V, m, rank=rank)
    ex = exact_attention(q, K, V, s)
    for mode in ('T', 'M'):
        for tau in (1e-3, 1e-2, 1e-1):
            r = aera_attention(q, K, V, summ, s, tau=tau, mode=mode)
            err = (r.out - ex).norm(dim=-1)
            assert torch.all(err <= r.cert * (1 + 1e-7) + 1e-10)
            assert torch.all(r.cert <= tau * (1 + 1e-9))
            assert torch.allclose(r.exact, ex, atol=1e-10)


def test_refine_all_is_exact():
    gen = torch.Generator().manual_seed(4)
    K, V, q = torch.randn(512, 8, generator=gen), torch.randn(512, 8, generator=gen), torch.randn(10, 8, generator=gen)
    summ = build_summaries(K, V, 16)
    s = 1 / math.sqrt(8)
    cp = coarse_pass(q, summ, s)
    Zex, Nex = exact_block_sums(q, K, V, summ, s, cp.shift)
    out, cert, _ = combine(cp, torch.ones_like(cp.g, dtype=torch.bool), Zex, Nex, summ.mu)
    assert torch.allclose(out, exact_attention(q, K, V, s), atol=1e-12)
    assert torch.all(cert == 0)


def test_greedy_is_optimal_for_surrogate():
    gen = torch.Generator().manual_seed(5)
    K, V, q = torch.randn(8 * 16, 8, generator=gen) * 2, torch.randn(8 * 16, 4, generator=gen), torch.randn(1, 8, generator=gen) * 2
    summ = build_summaries(K, V, 16)
    cp = coarse_pass(q, summ, 1 / math.sqrt(8))
    g = cp.g[0]
    for R in range(9):
        best = min(sum(g[i] for i in range(8) if i not in S) for S in itertools.combinations(range(8), R))
        top = g.sort(descending=True).values[R:].sum()
        assert abs(best - top) <= 1e-12 * max(1.0, float(best))
    # tolerance selection returns the smallest feasible R
    tau = float(cp.surrogate()[0]) * 0.3
    refined, R = select_by_tolerance(cp, tau)
    assert cp.surrogate(refined)[0] <= tau
    if R[0] > 0:
        smaller = refined.clone()
        smaller[0, cp.g[0].masked_fill(~refined[0], float('inf')).argmin()] = False
        assert cp.surrogate(smaller)[0] > tau


def test_morton_windows_contiguous():
    perm = morton_permutation(32, 32)
    ys, xs = perm // 32, perm % 32
    for m, w in ((16, 4), (64, 8), (256, 16)):
        for b in range(1024 // m):
            yb, xb = ys[b * m:(b + 1) * m], xs[b * m:(b + 1) * m]
            assert yb.max() - yb.min() == w - 1 and xb.max() - xb.min() == w - 1


def test_decision_certificate_sound():
    torch.manual_seed(0)
    model = CertViT(dim=32, heads=2).double().eval()
    with torch.no_grad():
        model.pool_bn.running_var.uniform_(0.5, 2.0)
        model.pool_bn.running_mean.normal_()
        x = torch.randn(3, 1, 32, 32)
        t = model.trunk(x)
        q, k, v = model.final_qkv(t)
    s = 1 / math.sqrt(q.shape[-1])
    summ = build_summaries(k, v, 64)
    cp = coarse_pass(q, summ, s)
    Zex, Nex = exact_block_sums(q, k, v, summ, s, cp.shift)
    for pol in ('global', 'uniform'):
        res = certify_decisions(model, t, cp, Zex, Nex, summ.mu, policy=pol)
        assert torch.all(res.sound)
        assert torch.all(res.pred == res.exact_pred)
        exact_logits = model.head(t, torch.nn.functional.scaled_dot_product_attention(q, k, v))
        assert torch.all(exact_logits.argmax(1) == res.exact_pred)


def test_regulariser_differentiable():
    torch.manual_seed(0)
    q = torch.randn(2, 2, 256, 8, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 2, 256, 8, dtype=torch.float32, requires_grad=True)
    v = torch.randn(2, 2, 256, 8, dtype=torch.float32, requires_grad=True)
    psi = certificate_surrogate(q, k, v, 64, 1 / math.sqrt(8), n_query=32)
    torch.log1p(psi / 0.01).mean().backward()
    assert torch.isfinite(k.grad).all() and k.grad.abs().sum() > 0


def test_decode_index_matches_dense():
    gen = torch.Generator().manual_seed(6)
    n, m, d = 4096, 64, 32
    cen = torch.randn(n // m, 1, d, generator=gen) * 2
    K = (cen + 0.2 * torch.randn(n // m, m, d, generator=gen)).reshape(n, d)
    V = torch.randn(n, d, generator=gen)
    idx = DecodeIndex(K.float(), V.float(), m, rank=4)
    s = 1 / math.sqrt(d)
    for i in range(5):
        q = (cen[i, 0] + 0.3 * torch.randn(d, generator=gen))
        out, cert, R = idx.query(q.float(), tau=0.02)
        ex = exact_attention(q[None], K, V, s)[0]
        assert (out.double() - ex).norm() <= cert * (1 + 1e-3) + 1e-4
        assert R < n // m


def test_oracle_range_bound_is_sound_and_cheaper():
    """eta_override with the true within-block range (diagnostic used on the LLM cache) keeps the
    certificate sound and never needs more blocks than the summary bound."""
    gen = torch.Generator().manual_seed(11)
    H, n, m, d = 2, 1024, 32, 16
    cen = torch.randn(H, n // m, 1, d, generator=gen) * 2
    K = (cen + 0.4 * torch.randn(H, n // m, m, d, generator=gen)).reshape(H, n, d)
    V = torch.randn(H, n, d, generator=gen)
    q = torch.randn(H, 64, d, generator=gen) * 1.5
    s = 1 / math.sqrt(d)
    summ = build_summaries(K, V, m)
    x = s * (torch.einsum('hqd,hnd->hqn', q, K).reshape(H, 64, n // m, m) - torch.einsum('hqd,hbd->hqb', q, summ.c).unsqueeze(-1))
    true_rng = x.abs().amax(-1)
    cp_s = coarse_pass(q, summ, s, mode='M')
    cp_o = coarse_pass(q, summ, s, mode='M', eta_override=true_rng)
    assert torch.all(true_rng <= cp_s.eta * (1 + 1e-12))
    Zex, Nex = exact_block_sums(q, K, V, summ, s, cp_o.shift)
    ex = exact_attention(q, K, V, s)
    for tau in (1e-2, 1e-1):
        ref_o, R_o = select_by_tolerance(cp_o, tau)
        _, R_s = select_by_tolerance(cp_s, tau)
        out, cert, _ = combine(cp_o, ref_o, Zex, Nex, summ.mu)
        assert torch.all((out - ex).norm(dim=-1) <= cert * (1 + 1e-7) + 1e-10)
        assert torch.all(R_o <= R_s)


def test_block_coherence_scale_invariant_and_zero_for_block_constant_keys():
    from aera.regularizer import block_coherence
    gen = torch.Generator().manual_seed(5)
    q = torch.randn(2, 128, 8, generator=gen)
    k = torch.randn(2, 128, 8, generator=gen)
    r1 = block_coherence(q, k, 16, 0.3, n_query=128, generator=torch.Generator().manual_seed(0))
    r2 = block_coherence(5 * q, k, 16, 0.3, n_query=128, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(r1, r2, atol=1e-6) and torch.all((r1 >= 0) & (r1 <= 1))
    kc = torch.randn(2, 8, 1, 8, generator=gen).expand(2, 8, 16, 8).reshape(2, 128, 8)
    assert block_coherence(q, kc, 16, 0.3, n_query=32).abs().max() < 1e-9
