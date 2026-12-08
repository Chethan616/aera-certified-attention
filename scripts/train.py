"""Train CertViT on MNIST / Fashion-MNIST (CPU).

T0: exact attention, no regulariser (lam = 0).
T1: exact attention + certificate loss lam * log1p(Psi_rel / tau_ref)          (--reg psi)
T2: exact attention + block-coherence loss lam * W/T (within-block share of the logit variance,
    scale-invariant, so switching attention off is not rewarded)                (--reg coherence)
Both regulariser values are logged in every run, so all runs are directly comparable.

Example:  python scripts/train.py --dataset mnist --lam 0 --out runs/mnist_T0
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from aera.data import load, random_shift  # noqa: E402
from aera.model import CertViT  # noqa: E402


def evaluate(model, x, y, bs=500):
    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out = model(x[i:i + bs])
            loss += F.cross_entropy(out, y[i:i + bs], reduction='sum').item()
            correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x), loss / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mnist')
    ap.add_argument('--epochs', type=float, default=2)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--tau_ref', type=float, default=0.01)
    ap.add_argument('--reg', default='psi', choices=['psi', 'coherence'])
    ap.add_argument('--reg_m', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    xtr, ytr = load(args.dataset, True)
    xte, yte = load(args.dataset, False)
    model = CertViT()
    model.set_regulariser(args.reg_m)          # always computed (logged); only optimised if lam > 0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(xtr) // args.bs
    total = int(args.epochs * steps_per_epoch)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    g = torch.Generator().manual_seed(args.seed)
    log = dict(args=vars(args), steps=[], params=sum(p.numel() for p in model.parameters()))
    t0 = time.time()
    step = 0
    run_ce, run_reg, run_coh, run_acc = 0.0, 0.0, 0.0, 0.0
    while step < total:
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(steps_per_epoch):
            if step >= total:
                break
            model.train()
            idx = perm[i * args.bs:(i + 1) * args.bs]
            xb = random_shift(xtr[idx], 2, generator=g)
            yb = ytr[idx]
            out = model(xb)
            ce = F.cross_entropy(out, yb)
            reg = model.reg_loss(args.tau_ref)
            coh = model.coherence_loss()
            pen = reg if args.reg == 'psi' else coh
            loss = ce + args.lam * pen if args.lam > 0 else ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run_ce += ce.item(); run_reg += reg.item(); run_coh += coh.item(); run_acc += (out.argmax(1) == yb).float().mean().item()
            if step % 50 == 0:
                rec = dict(step=step, ce=run_ce / 50, reg=run_reg / 50, coh=run_coh / 50, acc=run_acc / 50,
                           lr=sched.get_last_lr()[0], time=time.time() - t0)
                log['steps'].append(rec)
                print(json.dumps(rec), flush=True)
                run_ce, run_reg, run_coh, run_acc = 0.0, 0.0, 0.0, 0.0
    acc, tl = evaluate(model, xte, yte)
    log.update(test_acc=acc, test_loss=tl, train_time_s=time.time() - t0)
    print('test acc', acc, 'loss', tl, flush=True)
    torch.save(model.state_dict(), os.path.join(args.out, 'model.pt'))
    json.dump(log, open(os.path.join(args.out, 'train_log.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
