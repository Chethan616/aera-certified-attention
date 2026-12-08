"""E6 long-context single-query decoding (KV-cache setting): wall-clock of exact attention vs AERA.

Summaries are built once per key set (amortised over all future queries, as for a KV cache), and
each query is answered with the packed float32 DecodeIndex: a few matrix-vector products, a sort over
B blocks, and exact work only on the refined blocks.

Key families (d = dv = 64, block m = 64, rank r = 4):
  clustered : keys grouped by cluster (what a k-means reordering of the cache produces)
  smooth    : AR(1) sequence k_t = rho k_{t-1} + sqrt(1 - rho^2) e_t (local temporal smoothness)
  gaussian  : i.i.d. keys, the adversarial case; AERA must fall back to (near) exact cost

python scripts/bench_decode.py
"""
import argparse
import math
import statistics
import time

import torch

from common import save
from aera import DecodeIndex, exact_decode


def make(kind, n, d, m, gen):
    if kind == 'clustered':
        B = n // m
        cen = torch.randn(B, 1, d, generator=gen) * 1.5
        K = (cen + 0.25 * torch.randn(B, m, d, generator=gen)).reshape(n, d)
        vc = torch.randn(B, 1, d, generator=gen)
        V = (vc + 0.3 * torch.randn(B, m, d, generator=gen)).reshape(n, d)
        Q = cen[torch.randint(0, B, (64,), generator=gen), 0] + 0.5 * torch.randn(64, d, generator=gen)
    elif kind == 'smooth':
        rho = 0.995
        e = torch.randn(n, d, generator=gen)
        K = torch.empty(n, d)
        K[0] = e[0]
        c = math.sqrt(1 - rho ** 2)
        for t in range(1, n):               # vectorised in chunks below would be faster; n <= 262k is fine
            K[t] = rho * K[t - 1] + c * e[t]
        K = K * 1.5
        ev = torch.randn(n, d, generator=gen)
        V = torch.empty(n, d)
        V[0] = ev[0]
        for t in range(1, n):
            V[t] = rho * V[t - 1] + c * ev[t]
        Q = K[torch.randint(0, n, (64,), generator=gen)] + 0.5 * torch.randn(64, d, generator=gen)
    else:
        K = torch.randn(n, d, generator=gen)
        V = torch.randn(n, d, generator=gen)
        Q = torch.randn(64, d, generator=gen) * 1.5
    return K, V, Q


def ar1(n, d, rho, gen):
    e = torch.randn(n, d, generator=gen)
    # exact AR(1) via cumulative scaling in blocks of 4096 to keep it fast and stable
    out = torch.empty(n, d)
    c = math.sqrt(1 - rho ** 2)
    prev = e[0]
    out[0] = prev
    L = 4096
    powers = rho ** torch.arange(L, dtype=torch.float64)
    for s in range(1, n, L):
        blk = e[s:s + L].double() * c
        k = blk.shape[0]
        p = powers[:k]
        # x_t = rho^t x_0 + sum_{i<=t} rho^{t-i} c e_i ; compute with cumulative sums of scaled terms
        scaled = blk / p[:, None]
        cs = torch.cumsum(scaled, 0) * p[:, None]
        x = (rho * p[:, None]) * prev.double() + cs
        out[s:s + k] = x.float()
        prev = out[s + k - 1]
    return out


def make_fast(kind, n, d, m, gen):
    if kind != 'smooth':
        return make(kind, n, d, m, gen)
    K = ar1(n, d, 0.995, gen) * 1.5
    V = ar1(n, d, 0.995, gen)
    Q = K[torch.randint(0, n, (64,), generator=gen)] + 0.5 * torch.randn(64, d, generator=gen)
    return K, V, Q


def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--queries', type=int, default=24)
    ap.add_argument('--reps', type=int, default=7)
    ap.add_argument('--ns', default='4096,16384,65536,262144')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    d, m, r = 64, 64, 4
    rows = []
    for kind in ('clustered', 'smooth', 'gaussian'):
        for n in [int(v) for v in args.ns.split(',')]:
            gen = torch.Generator().manual_seed(n)
            K, V, Q = make_fast(kind, n, d, m, gen)
            t0 = time.perf_counter()
            idx = DecodeIndex(K, V, m, rank=r)
            build = time.perf_counter() - t0
            vscale = float((V - V.mean(0)).norm(dim=1).mean())
            s = 1 / math.sqrt(d)
            for tau_rel in (0.01, 0.05):
                tau = tau_rel * vscale
                te, ta, Rs, errs, certs, r32, viol = [], [], [], [], [], [], 0
                for qi in range(args.queries):
                    q = Q[qi].contiguous()
                    ex64 = exact_decode(q.double(), K.double(), V.double(), s)
                    out, cert, R = idx.query(q, tau)
                    err = float((out.double() - ex64).norm())
                    # float32 exact attention has its own rounding error; the certificate bounds the
                    # arithmetic in exact arithmetic, so allow twice that rounding (the dense fallback
                    # returns certificate 0 and is plain float32 exact attention)
                    e32 = float((exact_decode(q, K, V, s).double() - ex64).norm())
                    r32.append(e32 / vscale)
                    viol += int(err > cert * (1 + 1e-4) + 2 * e32 + 1e-6)
                    te.append(timeit(lambda: exact_decode(q, K, V, s), args.reps))
                    ta.append(timeit(lambda: idx.query(q, tau), args.reps))
                    Rs.append(R); errs.append(err / vscale); certs.append(cert / vscale)
                row = dict(kind=kind, n=n, B=n // m, tau_rel=tau_rel, exact_ms=1e3 * statistics.median(te),
                           aera_ms=1e3 * statistics.median(ta), speedup=statistics.median(te) / statistics.median(ta),
                           refined_frac=sum(Rs) / len(Rs) / (n // m), err_rel_median=statistics.median(errs),
                           cert_rel_median=statistics.median(certs), violations=viol,
                           exact32_rounding_rel_median=statistics.median(r32), queries=args.queries,
                           build_s=build, summary_bytes=idx.nbytes_summ, kv_bytes=(K.numel() + V.numel()) * 4,
                           bytes_read_frac=(idx.nbytes_summ + (sum(Rs) / len(Rs)) * m * 2 * d * 4) / ((K.numel() + V.numel()) * 4))
                rows.append(row)
                print(row, flush=True)
    save(dict(threads=args.threads, d=d, m=m, rank=r, rows=rows), f'decode_threads{args.threads}.json')


if __name__ == '__main__':
    main()
