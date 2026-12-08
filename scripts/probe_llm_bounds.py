"""E7b why the Qwen2.5-0.5B cache does not certify cheaply: bound looseness or real spread?

Same cache and queries as bench_llm.py (4096-token prefix, 64 queries, every layer and query head).
For a fixed tolerance we count the blocks AERA-M must read under four variants:

  summary         : the range bound eta from the block summary (what AERA can actually use)
  oracle_eta      : eta replaced by the true within-block range max_j |s q.(k_j - c_b)|.
                    Still a valid bound, so the certificate stays sound, but it needs every key:
                    it is the best any range summary could do.
  summary+outliers / oracle_eta+outliers :
                    64 outlier tokens per KV head (the first 4 tokens, which hold the attention
                    sink, and the 60 keys of largest norm) are moved into one block that is always
                    read exactly; the remaining 4032 tokens keep their order.

Full moments (no truncation), block sizes m = 64 and 16.   python scripts/probe_llm_bounds.py
"""
import argparse
import glob
import math
import os
import time
from collections import defaultdict

import torch

from bench_llm import capture_qwen
from common import ROOT, save
from aera import build_summaries, coarse_pass, combine, exact_block_sums, select_by_tolerance


def outlier_order(K: torch.Tensor, n_out: int = 64, n_first: int = 4) -> torch.Tensor:
    """Permutation putting n_first initial tokens and the largest-norm keys first."""
    norms = K.norm(dim=-1).clone()
    norms[:n_first] = float('inf')
    top = norms.topk(n_out).indices.sort().values
    mask = torch.ones(K.shape[0], dtype=torch.bool)
    mask[top] = False
    return torch.cat([top, torch.arange(K.shape[0])[mask]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--nq', type=int, default=64)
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
    layers, H, Hkv, dh = capture_qwen(model, ids)
    del model
    print(f'captured in {time.time() - t0:.0f}s', flush=True)
    ctx = args.ctx
    s = 1 / math.sqrt(dh)
    group = H // Hkv
    acc = defaultdict(lambda: defaultdict(float))
    per_layer = defaultdict(list)
    for li, (q, k, v) in enumerate(layers):
        Q = q[:, ctx:].double()
        Kc, Vc = k[:, :ctx].double(), v[:, :ctx].double()
        for outl in (False, True):
            if outl:
                perm = torch.stack([outlier_order(Kc[g]) for g in range(Hkv)])
                Kl = torch.stack([Kc[g, perm[g]] for g in range(Hkv)])
                Vl = torch.stack([Vc[g, perm[g]] for g in range(Hkv)])
            else:
                Kl, Vl = Kc, Vc
            Kh, Vh = Kl.repeat_interleave(group, 0), Vl.repeat_interleave(group, 0)
            for m in (64, 16):
                summ = build_summaries(Kh, Vh, m)
                B = summ.B
                vs = (Vh - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)
                x = s * (torch.einsum('hqd,hnd->hqn', Q, Kh).reshape(H, Q.shape[1], B, m)
                         - torch.einsum('hqd,hbd->hqb', Q, summ.c).unsqueeze(-1))
                true_rng = x.abs().amax(-1)
                for bound in ('summary', 'oracle_eta'):
                    cp = coarse_pass(Q, summ, s, mode='M', eta_override=true_rng if bound == 'oracle_eta' else None)
                    if outl:   # the outlier blocks (first 64 tokens) are always read
                        nb = 64 // m
                        cp.g[..., :nb] = cp.g.sum(-1, keepdim=True) * 2 + 1
                    Zex, Nex = exact_block_sums(Q, Kh, Vh, summ, s, cp.shift)
                    exact = summ.mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
                    for tr in (0.1, 0.03):
                        ref, R = select_by_tolerance(cp, tr * vs)
                        out, cert, _ = combine(cp, ref, Zex, Nex, summ.mu)
                        err = (out - exact).norm(dim=-1)
                        key = (bound + ('+outliers' if outl else ''), m, tr)
                        a = acc[key]
                        a['viol'] += int((err > cert * (1 + 1e-7) + 1e-10).sum())
                        a['R'] += float(R.double().sum()); a['cnt'] += R.numel(); a['B'] = B
                        per_layer[key].append(float(R.double().mean()) / B)
        print(f'layer {li} {time.time() - t0:.0f}s', flush=True)
    rows = []
    for (variant, m, tr), a in acc.items():
        rows.append(dict(variant=variant, m=m, tau_rel=tr, refined_frac=a['R'] / a['cnt'] / a['B'],
                         violations=int(a['viol']), queries=int(a['cnt']), per_layer=per_layer[(variant, m, tr)]))
        print({k: v for k, v in rows[-1].items() if k != 'per_layer'}, flush=True)
    save(dict(model=args.model, ctx=ctx, nq=args.nq, rows=rows, time_s=time.time() - t0), 'llm_qwen_bounds.json')


if __name__ == '__main__':
    main()
