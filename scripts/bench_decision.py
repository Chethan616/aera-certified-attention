"""E3 decision certification and E4 AERA in every layer.

E3: final attention layer served by AERA; refine until the class decision is PROVED equal to the
    exact-attention decision. Policies: 'global' (one sort over all query/head/block items, this
    work) and 'uniform' (one per-query tolerance derived from the margin).
E4: every attention layer served by AERA at a fixed relative tolerance; prediction agreement with
    the exact model and refined fraction per layer (no decision proof here: layer-1 errors pass
    through LayerNorm and an MLP, which v1 does not bound).

python scripts/bench_decision.py --model mnist_T0 --images 2000
"""
import argparse
import math
import time
from collections import defaultdict

import torch

from common import capture, dataset_of, load, load_model, save
from aera import (aera_attention, build_summaries, coarse_macs_per_block, coarse_pass, exact_block_sums)
from aera.decision import certify_decisions


def run_e3(model, x, y, idx, m, rank, mode, policy, bs):
    rows = defaultdict(list)
    t0 = time.time()
    for bi in range(0, len(idx), bs):
        ib = idx[bi:bi + bs]
        t, layers = capture(model, x[ib])
        q, k, v = layers[-1]
        s = 1 / math.sqrt(q.shape[-1])
        summ = build_summaries(k, v, m, rank=rank)
        cp = coarse_pass(q, summ, s, mode=mode)
        Zex, Nex = exact_block_sums(q, k, v, summ, s, cp.shift)
        r = certify_decisions(model, t, cp, Zex, Nex, summ.mu, policy=policy)
        rows['certified'] += r.certified.tolist()
        rows['coarse_certified'] += r.coarse_certified.tolist()
        rows['refined_frac'] += r.refined_frac.tolist()
        rows['iters'] += r.iters.tolist()
        rows['sound'] += r.sound.tolist()
        rows['max_ratio'] += r.max_ratio.tolist()
        rows['agree'] += (r.pred == r.exact_pred).tolist()
        rows['correct'] += (r.pred == y[ib]).tolist()
        rows['exact_correct'] += (r.exact_pred == y[ib]).tolist()
    n, d, dv = q.shape[-2], q.shape[-1], v.shape[-1]
    B = n // m
    coarse_ratio = B * coarse_macs_per_block(d, dv, rank) / (n * (d + dv))
    rf = torch.tensor(rows['refined_frac'], dtype=torch.float64)
    out = dict(m=m, rank=str(rank), mode=mode, policy=policy, images=len(idx),
               certified=sum(rows['certified']) / len(idx),
               coarse_certified=sum(rows['coarse_certified']) / len(idx),
               refined_frac_mean=float(rf.mean()), refined_frac_median=float(rf.median()),
               refined_frac_p90=float(rf.quantile(0.9)), refined_frac_max=float(rf.max()),
               coarse_mac_ratio=coarse_ratio, mac_ratio_mean=coarse_ratio + float(rf.mean()),
               iters_mean=sum(rows['iters']) / len(idx), all_sound=all(rows['sound']),
               max_err_over_bound=max(rows['max_ratio']), agreement=sum(rows['agree']) / len(idx),
               acc=sum(rows['correct']) / len(idx), exact_acc=sum(rows['exact_correct']) / len(idx),
               time_s=time.time() - t0, refined_frac_hist=torch.histc(rf.float(), bins=20, min=0, max=1).tolist())
    print({k_: v_ for k_, v_ in out.items() if k_ != 'refined_frac_hist'}, flush=True)
    return out


def run_e4(model, x, y, idx, tau_rel, m, bs, mode='T'):
    stats = defaultdict(lambda: defaultdict(float))

    def make_backend(li):
        def backend(q, k, v):
            q64, k64, v64 = q.double(), k.double(), v.double()
            summ = build_summaries(k64, v64, m)
            vscale = (v64 - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)
            r = aera_attention(q64, k64, v64, summ, 1 / math.sqrt(q.shape[-1]), tau=tau_rel * vscale, mode=mode)
            st = stats[li]
            st['R'] += float(r.R.double().sum()); st['cnt'] += r.R.numel(); st['B'] = summ.B
            st['viol'] += int(((r.out - r.exact).norm(dim=-1) > r.cert * (1 + 1e-7) + 1e-10).sum())
            return r.out.to(q.dtype)
        return backend

    mods = model.attn_modules()
    agree = correct = exact_correct = 0
    with torch.no_grad():
        for bi in range(0, len(idx), bs):
            ib = idx[bi:bi + bs]
            p_ex = model(x[ib]).argmax(1)
            for li, a in enumerate(mods):
                a.backend = make_backend(li)
            p = model(x[ib]).argmax(1)
            for a in mods:
                a.backend = None
            agree += int((p == p_ex).sum()); correct += int((p == y[ib]).sum()); exact_correct += int((p_ex == y[ib]).sum())
    out = dict(tau_rel=tau_rel, m=m, mode=mode, images=len(idx), agreement=agree / len(idx), acc=correct / len(idx),
               exact_acc=exact_correct / len(idx),
               refined_frac_per_layer=[stats[li]['R'] / stats[li]['cnt'] / stats[li]['B'] for li in range(len(mods))],
               violations=sum(stats[li]['viol'] for li in range(len(mods))))
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', type=int, default=2000)
    ap.add_argument('--e4_images', type=int, default=1000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--variants', action='store_true', help='also m=16, rank 4 and AERA-M')
    ap.add_argument('--policies', default='global,uniform')
    ap.add_argument('--skip_e4', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.model)
    x, y = load(dataset_of(args.model), False)
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(1))[:args.images]
    e3 = [run_e3(model, x, y, idx, 64, None, 'T', pol, args.bs) for pol in args.policies.split(',')]
    if args.variants:
        e3.append(run_e3(model, x, y, idx, 64, None, 'M', 'global', args.bs))
        e3.append(run_e3(model, x, y, idx, 64, 4, 'T', 'global', args.bs))
        e3.append(run_e3(model, x, y, idx, 16, None, 'T', 'global', args.bs))
    e4 = [] if args.skip_e4 else [run_e4(model, x, y, idx[:args.e4_images], tr, 64, args.bs) for tr in (0.1, 0.03, 0.01)]
    save(dict(model=args.model, e3=e3, e4=e4), f'decision_{args.model}.json')


if __name__ == '__main__':
    main()
