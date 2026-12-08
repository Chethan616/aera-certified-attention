"""E7 real language-model KV cache: Qwen2.5-0.5B (24 layers, 14 query heads, 2 KV heads, RoPE).

A 4096-token prefix of English technical text fills the KV cache; the next 64 tokens are the
queries, each attending to the cached prefix (the part a decoder would read from memory; its own
recent tokens would be computed exactly in any deployment). For every layer and query head we
serve the prefix attention with AERA and record the certified cost and soundness, and compare the
error at an equal block budget with top-k dropping and zero-order compensation.

Block layouts over the cache (per KV head, shared by the query heads of the group):
  contiguous : consecutive 64-token chunks (what a paged KV cache stores)
  pca_tree   : balanced recursive median splits along the top principal direction of the keys,
               a cheap, equal-size clustering computed once when the cache is written.

python scripts/bench_llm.py
"""
import argparse
import glob
import math
import os
import time
from collections import defaultdict

import torch

from common import ROOT, save
from aera import (aera_cost_ratio, build_summaries, coarse_pass, combine, exact_block_sums, select_by_tolerance,
                  select_top)


def pca_tree_order(K: torch.Tensor, m: int) -> torch.Tensor:
    """Balanced binary splits along the leading principal direction until leaves hold m keys."""
    def split(idx):
        if len(idx) <= m:
            return [idx]
        X = K[idx] - K[idx].mean(0)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        order = idx[torch.argsort(X @ Vh[0])]
        h = len(order) // 2
        return split(order[:h]) + split(order[h:])
    return torch.cat(split(torch.arange(K.shape[0])))


@torch.no_grad()
def capture_qwen(model, ids):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    out = model(ids, output_hidden_states=True, use_cache=True)
    hs = out.hidden_states
    cfg = model.config
    H, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    dh = cfg.hidden_size // H
    L = ids.shape[1]
    pos = torch.arange(L).unsqueeze(0)
    layers = []
    for li, layer in enumerate(model.model.layers):
        x = layer.input_layernorm(hs[li])
        at = layer.self_attn
        q = at.q_proj(x).view(1, L, H, dh).transpose(1, 2)
        k = at.k_proj(x).view(1, L, Hkv, dh).transpose(1, 2)
        v = at.v_proj(x).view(1, L, Hkv, dh).transpose(1, 2)
        cos, sin = model.model.rotary_emb(v, pos)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        # sanity: matches the model's own cache
        kc = out.past_key_values[li][0] if isinstance(out.past_key_values, (list, tuple)) else out.past_key_values.layers[li].keys
        assert torch.allclose(k, kc, atol=1e-3), f'RoPE mismatch in layer {li}'
        layers.append((q[0], k[0], v[0]))
    return layers, H, Hkv, dh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--nq', type=int, default=64)
    ap.add_argument('--m', type=int, default=64)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).eval()
    files = sorted(glob.glob(os.path.join(ROOT, 'research', 'notes', 'text', '*.txt')))
    pick = [f for f in files if any(k in f for k in ('vaswani', 'dao_flashattention', 'kitaev', 'choromanski', 'wang_linformer'))]
    text = '\n\n'.join(open(f, errors='ignore').read() for f in pick)
    ids = tok(text, return_tensors='pt').input_ids[:, :args.ctx + args.nq]
    assert ids.shape[1] == args.ctx + args.nq, ids.shape
    layers, H, Hkv, dh = capture_qwen(model, ids)
    print(f'captured {len(layers)} layers in {time.time() - t0:.0f}s', flush=True)
    del model

    m, ctx = args.m, args.ctx
    s = 1 / math.sqrt(dh)
    group = H // Hkv
    rows = []
    acc = defaultdict(lambda: defaultdict(float))
    for li, (q, k, v) in enumerate(layers):
        Q = q[:, ctx:].double()                          # (H, nq, dh)
        Kc, Vc = k[:, :ctx].double(), v[:, :ctx].double()  # (Hkv, ctx, dh)
        for layout in ('contiguous', 'pca_tree'):
            if layout == 'pca_tree':
                perm = torch.stack([pca_tree_order(Kc[g], m) for g in range(Hkv)])
                Kl = torch.stack([Kc[g, perm[g]] for g in range(Hkv)])
                Vl = torch.stack([Vc[g, perm[g]] for g in range(Hkv)])
            else:
                Kl, Vl = Kc, Vc
            # expand KV heads to query heads (GQA)
            Kh = Kl.repeat_interleave(group, 0)
            Vh = Vl.repeat_interleave(group, 0)
            for rank in (4, 8):
                summ = build_summaries(Kh, Vh, m, rank=rank)
                vs = (Vh - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)   # (H, 1)
                for mode in ('M', 'T'):
                    cp = coarse_pass(Q, summ, s, mode=mode)
                    Zex, Nex = exact_block_sums(Q, Kh, Vh, summ, s, cp.shift)
                    exact = summ.mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
                    if rank == 8 and mode == 'M':
                        # spread diagnostics: true within-block logit range vs summary bound, weighted by block mass
                        x = s * (torch.einsum('hqd,hnd->hqn', Q, Kh).reshape(H, Q.shape[1], summ.B, m)
                                 - torch.einsum('hqd,hbd->hqb', Q, summ.c).unsqueeze(-1))
                        true_rng = x.abs().amax(-1)
                        mass = Zex / Zex.sum(-1, keepdim=True)
                        diag = acc[('spread', layout)]
                        order = true_rng.flatten().argsort()
                        cw = mass.flatten()[order].cumsum(0) / mass.sum()
                        diag.setdefault('wmed', []).append(float(true_rng.flatten()[order][torch.searchsorted(cw, torch.tensor(0.5, dtype=cw.dtype))]))
                        diag.setdefault('med', []).append(float(true_rng.median()))
                        diag.setdefault('ratio', []).append(float((cp.eta / true_rng.clamp_min(1e-9)).median()))
                        diag.setdefault('top_mass', []).append(float(mass.amax(-1).median()))
                    for tr in (0.1, 0.03, 0.01):
                        ref, R = select_by_tolerance(cp, tr * vs)
                        out, cert, _ = combine(cp, ref, Zex, Nex, summ.mu)
                        err = (out - exact).norm(dim=-1)
                        a = acc[(layout, rank, mode, tr)]
                        a['viol'] += int((err > cert * (1 + 1e-7) + 1e-10).sum())
                        a['R'] += float(R.double().sum()); a['cnt'] += R.numel()
                        a['coarse_only'] += int((R == 0).sum())
                        a['max_over_tau'] = max(a['max_over_tau'], float((err / (tr * vs)).max()))
                        for h in range(H):
                            rows.append(dict(layer=li, head=h, layout=layout, rank=rank, mode=mode, tau_rel=tr,
                                             refined_frac=float(R[h].double().mean()) / summ.B))
                    if rank == 8 and mode == 'T':
                        # equal budget: R = B/8 blocks read exactly
                        Rb = summ.B // 8
                        keep = select_top(cp.a + cp.eta, Rb)
                        mu = summ.mu.unsqueeze(-2)
                        o_top = mu + (Nex * keep.unsqueeze(-1)).sum(-2) / (Zex * keep).sum(-1).unsqueeze(-1)
                        Zz = torch.where(keep, Zex, cp.ea * m).sum(-1)
                        Nz = torch.where(keep.unsqueeze(-1), Nex, (cp.ea * m).unsqueeze(-1) * summ.ubar.unsqueeze(-3)).sum(-2)
                        o_zero = mu + Nz / Zz.unsqueeze(-1)
                        o_aera = combine(cp, select_top(cp.g, Rb), Zex, Nex, summ.mu)[0]
                        for name, o in (('topk_drop', o_top), ('zero_order', o_zero), ('aeraT', o_aera)):
                            e = ((o - exact).norm(dim=-1) / vs).flatten()
                            acc[('eb', layout, name)]['err_sum_log'] += float(torch.log10(e.clamp_min(1e-12)).sum())
                            acc[('eb', layout, name)]['cnt'] += e.numel()
        print(f'layer {li} done {time.time() - t0:.0f}s', flush=True)

    summary = []
    for key, a in acc.items():
        if key[0] == 'spread':
            import statistics as st
            summary.append(dict(kind='spread', layout=key[1], true_range_median=st.median(a['med']),
                                true_range_mass_weighted_median=st.median(a['wmed']),
                                bound_over_true_median=st.median(a['ratio']), top_block_mass_median=st.median(a['top_mass']),
                                per_layer_mass_weighted=a['wmed']))
            continue
        if key[0] == 'eb':
            summary.append(dict(kind='equal_budget', layout=key[1], method=key[2], R_over_B=0.125,
                                err_geomean=10 ** (a['err_sum_log'] / a['cnt'])))
            continue
        layout, rank, mode, tr = key
        Rm = a['R'] / a['cnt']
        B = ctx // m
        summary.append(dict(kind='tolerance', layout=layout, rank=rank, mode=mode, tau_rel=tr, queries=int(a['cnt']),
                            violations=int(a['viol']), max_err_over_tau=a['max_over_tau'], refined_frac=Rm / B,
                            coarse_only_frac=a['coarse_only'] / a['cnt'],
                            mac_ratio=aera_cost_ratio(Rm, ctx, m, dh, dh, rank)))
    for r in summary:
        print(r, flush=True)
    save(dict(model=args.model, ctx=ctx, nq=args.nq, m=m, heads=H, kv_heads=Hkv, layers=len(layers),
              summary=summary, per_head=rows, time_s=time.time() - t0), f'llm_qwen_m{m}.json')


if __name__ == '__main__':
    main()
