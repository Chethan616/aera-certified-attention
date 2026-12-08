"""E1 + E2 on trained CertViT models: certificate soundness and cost on learned attention, and an
equal-budget comparison with top-k dropping and zero-order compensation.

E1 (tolerance mode): for every attention layer, block size m, storage rank, AERA mode and tolerance
    tau = tau_rel * mean_j ||v_j - mu||  (per image and head), all 1024 queries of every image:
    violations, refined fraction, MAC ratio, tightness, Spearman(cert, error).
E2 (budget mode, final layer): output error at equal block budget and prediction flips
    (decision differs from the exact-attention model) for each method.

python scripts/bench_attention.py --model mnist_T0 --images 200
"""
import argparse
import math
import time
from collections import defaultdict

import torch

from common import capture, dataset_of, load, load_model, save, spearman
from aera import (aera_cost_ratio, build_summaries, coarse_pass, combine, exact_block_sums, select_by_tolerance,
                  select_top)

TAUS = [0.3, 0.1, 0.03, 0.01, 0.003]
CONFIGS = [  # (mode, cert_style)
    ('T', 'sandwich'), ('M', 'sandwich'), ('T', 'taylor')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', type=int, default=200)
    ap.add_argument('--flip_images', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--skip_e2', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.model)
    x, y = load(dataset_of(args.model), False)
    gen = torch.Generator().manual_seed(0)
    sel = torch.randperm(len(x), generator=gen)
    t0 = time.time()

    # ------------------------------------------------------------------ E1
    acc = defaultdict(lambda: defaultdict(list))
    imgs = sel[:args.images]
    for bi in range(0, len(imgs), args.bs):
        xb = x[imgs[bi:bi + args.bs]]
        _, layers = capture(model, xb)
        for li, (q, k, v) in enumerate(layers):
            s = 1 / math.sqrt(q.shape[-1])
            n, d, dv = q.shape[-2], q.shape[-1], v.shape[-1]
            for m in (16, 64):
                for rank in (None, 4):
                    summ = build_summaries(k, v, m, rank=rank)
                    vscale = (v - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)   # (Bi, H, 1)
                    Zex = Nex = None
                    for mode, style in CONFIGS:
                        if rank is not None and style == 'taylor':
                            continue
                        cp = coarse_pass(q, summ, s, mode=mode, cert_style=style)
                        if Zex is None:
                            Zex, Nex = exact_block_sums(q, k, v, summ, s, cp.shift)
                            exact = summ.mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
                        for tau_rel in TAUS:
                            tau = tau_rel * vscale
                            refined, R = select_by_tolerance(cp, tau)
                            out, cert, _ = combine(cp, refined, Zex, Nex, summ.mu)
                            err = (out - exact).norm(dim=-1)
                            key = (li, m, str(rank), mode, style, tau_rel)
                            a = acc[key]
                            a['viol'].append(int((err > cert * (1 + 1e-7) + 1e-10).sum()))
                            a['over_tau'].append(float((err / tau).max()))
                            Rf = R.double().flatten()
                            a['R_sum'].append(float(Rf.sum())); a['R0'].append(int((Rf == 0).sum())); a['cnt'].append(len(Rf))
                            pick = torch.randint(0, len(Rf), (2048,), generator=gen)
                            a['cert_rel'].append((cert / tau).flatten()[pick].float())
                            a['err_rel'].append((err / tau).flatten()[pick].float())
                            a['B'] = summ.B
                            a['n'], a['d'], a['dv'] = n, d, dv
        if bi % 40 == 0:
            print(f'E1 {bi + len(xb)}/{len(imgs)} images  {time.time() - t0:.0f}s', flush=True)

    e1 = []
    for key, a in acc.items():
        li, m, rank, mode, style, tau_rel = key
        cnt = sum(a['cnt'])
        Rmean = sum(a['R_sum']) / cnt
        cert = torch.cat(a['cert_rel']).double()
        err = torch.cat(a['err_rel']).double()
        nz = err > 1e-6
        sub = torch.arange(len(err))
        rk = None if rank == 'None' else int(rank)
        e1.append(dict(layer=li, m=m, rank=rank, mode=mode, cert_style=style, tau_rel=tau_rel,
                       queries=int(cnt), violations=int(sum(a['viol'])), max_err_over_tau=max(a['over_tau']),
                       refined_frac=Rmean / a['B'], coarse_only_frac=sum(a['R0']) / cnt,
                       keys_read_frac=Rmean * m / a['n'],
                       mac_ratio=aera_cost_ratio(Rmean, a['n'], m, a['d'], a['dv'], rk),
                       tight_median=float((cert[nz] / err[nz]).median()) if nz.any() else float('nan'),
                       err_over_tau_median=float(err.median()), cert_over_tau_median=float(cert.median()),
                       spearman=spearman(cert[sub], err[sub])))
    print(f'E1 done {time.time() - t0:.0f}s', flush=True)

    # ------------------------------------------------------------------ E2 (final layer, equal budget)
    budgets = {64: [0, 1, 2, 4, 8], 16: [0, 2, 4, 8, 16, 32]}
    e2acc = defaultdict(lambda: defaultdict(list))
    fl = sel[:0] if args.skip_e2 else sel[:args.flip_images]
    for bi in range(0, len(fl), args.bs * 2):
        idx = fl[bi:bi + args.bs * 2]
        xb, yb = x[idx], y[idx]
        t, layers = capture(model, xb)
        q, k, v = layers[-1]
        s = 1 / math.sqrt(q.shape[-1])
        for m in (16, 64):
            summ = build_summaries(k, v, m, rank=None)
            vscale = (v - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)
            cpT = coarse_pass(q, summ, s, mode='T')
            cpM = coarse_pass(q, summ, s, mode='M')
            Zex, Nex = exact_block_sums(q, k, v, summ, s, cpT.shift)
            exact = summ.mu.unsqueeze(-2) + Nex.sum(-2) / Zex.sum(-1).unsqueeze(-1)
            y_ex = model.logits64(t, exact)
            p_ex = y_ex.argmax(1)
            mu = summ.mu.unsqueeze(-2)
            ea_m = (cpT.ea * m).unsqueeze(-1)
            for R in budgets[m]:
                outs = {}
                # all score-ranked methods use the same Quest-style selection (block max-score upper bound)
                quest = select_top(cpT.a + cpT.eta, R)
                if R > 0:   # top-k dropping: attend only to the kept blocks
                    outs['topk_drop'] = mu + (Nex * quest.unsqueeze(-1)).sum(-2) / (Zex * quest).sum(-1).unsqueeze(-1)
                # zero-order compensation (centroid term for every skipped block)
                Zz = torch.where(quest, Zex, cpT.ea * m).sum(-1)
                Nz = torch.where(quest.unsqueeze(-1), Nex, ea_m * summ.ubar.unsqueeze(-3)).sum(-2)
                outs['zero_order'] = mu + Nz / Zz.unsqueeze(-1)
                outs['aeraT_questsel'] = combine(cpT, quest, Zex, Nex, summ.mu)[0]
                outs['aeraT'] = combine(cpT, select_top(cpT.g, R), Zex, Nex, summ.mu)[0]
                outs['aeraM'] = combine(cpM, select_top(cpM.g, R), Zex, Nex, summ.mu)[0]
                for meth, o in outs.items():
                    if o is None:
                        continue
                    rel = ((o - exact).norm(dim=-1) / vscale).flatten()
                    rel = rel[torch.randint(0, len(rel), (4096,), generator=gen)].float()
                    yh = model.logits64(t, o)
                    a = e2acc[(m, R, meth)]
                    a['err'].append(rel)
                    a['flip'].append(int((yh.argmax(1) != p_ex).sum()))
                    a['correct'].append(int((yh.argmax(1) == yb).sum()))
                    a['n'].append(len(yb))
                ea = e2acc[(m, 'exact', 'exact')]
                if R == budgets[m][0]:
                    ea['correct'].append(int((p_ex == yb).sum()))
                    ea['n'].append(len(yb))
        if bi % 400 == 0:
            print(f'E2 {bi + len(idx)}/{len(fl)}  {time.time() - t0:.0f}s', flush=True)
    e2 = []
    for (m, R, meth), a in e2acc.items():
        n = sum(a['n'])
        row = dict(m=m, R=R, method=meth, images=n, acc=sum(a['correct']) / n)
        if a['err']:
            err = torch.cat(a['err'])
            row.update(err_median=float(err.median()), err_p99=float(err.double().quantile(0.99)),
                       err_mean=float(err.mean()), flips=sum(a['flip']), flip_rate=sum(a['flip']) / n)
        e2.append(row)
    save(dict(model=args.model, images=args.images, flip_images=args.flip_images, e1=e1, e2=e2,
              time_s=time.time() - t0), f'attention_{args.model}.json')
    print(f'done {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
