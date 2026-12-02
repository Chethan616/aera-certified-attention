"""Numerical sanity checks for the AERA certificates (synthetic data only).

Notation (per query q, head dim d, scale s = 1/sqrt(d)):
  block b: keys k_j = c_b + D_j (sum_j D_j = 0), values centred u_j = v_j - mu = ubar_b + w_j (sum_j w_j = 0)
  a_b = s q.c_b,  x_j = s q.D_j  (sum_j x_j = 0)
  Z_b = e^{a_b} sum_j e^{x_j},  N_b = e^{a_b} sum_j e^{x_j} u_j
Second-order block estimate:
  Zhat_b = e^{a_b} (m + 0.5 s^2 q^T S_b q),              S_b = sum_j D_j D_j^T
  Nhat_b = e^{a_b} (ubar_b * (m + 0.5 s^2 q^T S_b q) + s C_b^T q),   C_b = sum_j D_j w_j^T
Certified remainders, with eta_b >= max_j |x_j| computed from summaries only:
  |Z_b - Zhat_b|   <= e^{a_b} * eta e^eta / 6 * s^2 q^T S_b q                       (T1a)
  ||N_b - Nhat_b|| <= e^{a_b} * (||ubar|| eta e^eta/6 + omega_b e^eta/2) * s^2 q^T S_b q   (T1b)
  omega_b = max_j ||w_j||
Output certificate (T2), Uinf = max_j ||u_j||:
  ||o - ohat|| <= (E_N + Uinf E_Z) / Zhat,   E_* = sum over approximated blocks of the bounds above.
Selection-independent surrogate (T3): Zhat >= D0 = sum_b m e^{a_b}  (Jensen), so
  ||o - ohat|| <= sum_{b approx} g_b / D0,  g_b = e^{a_b}(epsN_b + Uinf epsZ_b): top-R greedy is optimal.
Low-rank variants add the truncation residual of S_b and C_b to the bounds (see lowrank_* below).
"""
import argparse, json, math, os, time
import numpy as np

rng_global = np.random.default_rng(0)

# ----------------------------------------------------------------------------- summaries
def block_summaries(K, V, m, mu, r=None):
    """K: (n,d), V: (n,dv); blocks are consecutive groups of m rows (caller orders tokens)."""
    n, d = K.shape
    B = n // m
    Kb = K[:B*m].reshape(B, m, d)
    Ub = (V[:B*m] - mu).reshape(B, m, -1)
    c = Kb.mean(1)                                  # (B,d)
    D = Kb - c[:, None]                             # (B,m,d)
    ubar = Ub.mean(1)                               # (B,dv)
    W = Ub - ubar[:, None]
    S = np.einsum('bmi,bmj->bij', D, D)             # (B,d,d)
    C = np.einsum('bmi,bmj->bij', D, W)             # (B,d,dv)
    radius = np.linalg.norm(D, axis=2).max(1)       # ball
    box = np.abs(D).max(1)                          # (B,d) per-coordinate max (Quest-like box)
    omega = np.linalg.norm(W, axis=2).max(1)
    summ = dict(c=c, D=D, ubar=ubar, W=W, S=S, C=C, radius=radius, box=box, omega=omega, m=m, B=B,
                dmax=D.max(1), dmin=D.min(1))
    if r is not None:  # PCA-box: D_j = U alpha_j + rho_j
        evals, evecs = np.linalg.eigh(S)            # ascending
        U = evecs[:, :, ::-1][:, :, :r]             # (B,d,r)
        lam = evals[:, ::-1]
        alpha = np.einsum('bmd,bdr->bmr', D, U)
        rho = D - np.einsum('bmr,bdr->bmd', alpha, U)
        summ.update(U=U, lam_r=lam[:, :r], lam_tail=np.maximum(lam[:, r], 0) if r < d else np.zeros(B),
                    abox=np.abs(alpha).max(1), rho=np.linalg.norm(rho, axis=2).max(1))
        # low-rank cross-covariance via SVD
        Uc, sc, Vct = np.linalg.svd(C, full_matrices=False)
        summ.update(Cr_U=Uc[:, :, :r] * sc[:, None, :r], Cr_V=Vct[:, :r, :],
                    C_tail=sc[:, r] if r < sc.shape[1] else np.zeros(B))
    return summ

def eta_bounds(q, summ, s):
    """Upper bounds on max_j |x_j| from summaries only. Returns dict of (B,) arrays."""
    qn = np.linalg.norm(q)
    out = dict(ball=s * qn * summ['radius'], box=s * (np.abs(q)[None] * summ['box']).sum(1))
    if 'U' in summ:
        Uq = np.einsum('bdr,d->br', summ['U'], q)
        perp = np.sqrt(np.maximum(qn**2 - (Uq**2).sum(1), 0))
        out['pcabox'] = s * ((np.abs(Uq) * summ['abox']).sum(1) + perp * summ['rho'])
    out['best'] = np.minimum.reduce([out[k] for k in out])
    # one-sided ranges: max_j x_j <= plus, max_j (-x_j) <= minus  (per-coordinate min/max, as in Quest)
    hi_c = np.maximum(q[None] * summ['dmax'], q[None] * summ['dmin'])
    lo_c = np.minimum(q[None] * summ['dmax'], q[None] * summ['dmin'])
    out['plus'] = np.minimum(s * hi_c.sum(1), out['best'])
    out['minus'] = np.minimum(-s * lo_c.sum(1), out['best'])
    return out

# ----------------------------------------------------------------------------- AERA estimate
def aera_estimate(q, summ, s, order=2, lowrank=False, eta_kind='best'):
    """Per-block estimates and certified bounds (in units of e^{a_b}; caller multiplies)."""
    m = summ['m']
    a = s * summ['c'] @ q                                           # (B,)
    if lowrank:
        Uq = np.einsum('bdr,d->br', summ['U'], q)
        qSq = (summ['lam_r'] * Uq**2).sum(1)                        # q^T S_r q
        qSq_up = qSq + summ['lam_tail'] * (q @ q)                   # >= q^T S q
        Ctq = np.einsum('br,brv->bv', np.einsum('bdr,d->br', summ['Cr_U'], q), summ['Cr_V'])
        Ctq_err = summ['C_tail'] * np.linalg.norm(q)                # ||(C - C_r)^T q||
    else:
        qSq = np.einsum('d,bde,e->b', q, summ['S'], q)
        qSq_up = qSq
        Ctq = np.einsum('bdv,d->bv', summ['C'], q)
        Ctq_err = np.zeros_like(a)
    eta = eta_bounds(q, summ, s)[eta_kind]
    ee = np.exp(eta)
    ubar_n = np.linalg.norm(summ['ubar'], axis=1)
    sq = s * s
    if order in ('sandwich', 'hybrid', '0S', 'sandwich_a', 'hybrid_a'):
        # Exponential sandwich lemma: phi(t) = (e^t-1-t)/t^2 is increasing, so for x in [-em, ep]
        #   phi(-em) x^2 <= e^x - 1 - x <= phi(ep) x^2  =>  sum e^x in [m + phi(-em) Q, m + phi(ep) Q]
        if order.endswith('_a'):     # asymmetric range from per-coordinate min/max (Quest-style) + symmetric bounds
            eb = eta_bounds(q, summ, s)
            ep, em = eb['plus'], eb['minus']
        else:
            ep = em = eta
        Qlo, Qhi = sq * qSq, sq * qSq_up
        lo = m + phi(-em) * Qlo
        hi = m + phi(ep) * Qhi
        if order.startswith('sandwich'):          # midpoint = minimax estimate given (m, Q, range)
            zhat = 0.5 * (lo + hi)
        elif order.startswith('hybrid'):          # Taylor-2 estimate, certified by the sandwich
            zhat = m + 0.5 * Qlo
        else:                                     # '0S': zero-order estimate, certified by the sandwich
            zhat = np.full_like(a, m)
        if order == '0S':
            nhat = m * summ['ubar']
            lo = np.minimum(lo, m)
            epsN_extra = s * (np.linalg.norm(Ctq, axis=1) + Ctq_err) + phi(ep) * summ['omega'] * Qhi
        else:
            nhat = summ['ubar'] * zhat[:, None] + s * Ctq
            # sum e^x w = s C^T q + sum phi(x_j) x_j^2 w_j,  0 < phi(x_j) <= phi(ep)
            epsN_extra = phi(ep) * summ['omega'] * Qhi + s * Ctq_err
        epsZ = np.maximum(hi - zhat, zhat - lo)
        epsN = ubar_n * epsZ + epsN_extra
        return a, zhat, nhat, epsZ, epsN, np.minimum(lo, zhat)
    if order == 0:   # cluster-mean / zero-order compensation (Clustered attention, PISA block zero-order, SVG-EAR)
        zhat = np.full_like(a, m)
        nhat = m * summ['ubar']
        # |sum e^x - m| <= sum |e^x - 1 - x| <= e^eta/2 * sum x^2 ;  N: |sum(e^x -1) u| <= ...
        epsZ = 0.5 * ee * sq * qSq_up
        epsN = ubar_n * epsZ + _first_order_N_bound(q, summ, s, ee, sq, qSq_up, Ctq, Ctq_err)
    else:
        zhat = m + 0.5 * sq * qSq
        nhat = summ['ubar'] * zhat[:, None] + s * Ctq
        epsZ = (eta * ee / 6.0) * sq * qSq_up + 0.5 * sq * (qSq_up - qSq)
        epsN = ubar_n * epsZ + 0.5 * ee * summ['omega'] * sq * qSq_up + s * Ctq_err
    return a, zhat, nhat, epsZ, epsN, np.full_like(a, m)   # Jensen: Z_b >= m e^{a_b}

def phi(t):
    """(e^t - 1 - t)/t^2, increasing on R, phi(0)=1/2; series near 0 for stability."""
    t = np.asarray(t, dtype=float)
    small = np.abs(t) < 1e-3
    ts = np.where(small, 1.0, t)
    big = (np.expm1(ts) - ts) / ts**2
    ser = 0.5 + t / 6 + t**2 / 24
    return np.where(small, ser, big)

def _first_order_N_bound(q, summ, s, ee, sq, qSq_up, Ctq, Ctq_err):
    # zero-order drops sum_j x_j w_j = s C^T q exactly (it is computable but omitted by design) plus the rest
    return s * (np.linalg.norm(Ctq, axis=1) + Ctq_err) + 0.5 * ee * summ['omega'] * sq * qSq_up

# ----------------------------------------------------------------------------- full certified attention
def exact_attention(q, K, V, s):
    z = s * K @ q
    z -= z.max()
    p = np.exp(z); p /= p.sum()
    return p @ V, p

def aera_attention(q, K, V, summ, s, mu, tau, order=2, lowrank=False, budget=None, eta_kind='best'):
    """One-shot greedy selection by the surrogate certificate, then a-posteriori certificate.
    Returns output, certified bound, number of refined blocks, number of q.k evaluations."""
    m, B = summ['m'], summ['B']
    a, zhat, nhat, epsZ, epsN, lo = aera_estimate(q, summ, s, order, lowrank, eta_kind)
    shift = a.max()
    ea = np.exp(a - shift)
    Uinf = summ['Uinf']
    g = ea * (epsN + Uinf * epsZ)
    D0 = (lo * ea).sum()          # certified lower bound on Z (and on Zhat) for every refinement set
    order_idx = np.argsort(-g)
    cum_tail = g.sum() - np.concatenate([[0], np.cumsum(g[order_idx])])   # surrogate after refining first R
    if budget is None:
        ok = np.nonzero(cum_tail / D0 <= tau)[0]
        R = int(ok[0]) if len(ok) else B
    else:
        R = min(budget, B)
    refined = np.zeros(B, bool); refined[order_idx[:R]] = True
    # exact part
    Kb = K[:B*m].reshape(B, m, -1); Ub = (V[:B*m] - mu).reshape(B, m, -1)
    if R:
        zr = s * np.einsum('bmd,d->bm', Kb[refined], q) - shift
        er = np.exp(zr)
        Z_ex = er.sum(); N_ex = np.einsum('bm,bmv->v', er, Ub[refined])
    else:
        Z_ex, N_ex = 0.0, 0.0
    A = ~refined
    Zh = Z_ex + (ea[A] * zhat[A]).sum()
    Nh = N_ex + (ea[A, None] * nhat[A]).sum(0)
    out = Nh / Zh
    EZ = (ea[A] * epsZ[A]).sum(); EN = (ea[A] * epsN[A]).sum()
    cert = (EN + Uinf * EZ) / Zh
    fallback = False
    if budget is None and cert > tau:   # T4: fall back to exact
        o, _ = exact_attention(q, K, V - mu, s)
        return o + mu, 0.0, B, B * m + B, True, np.ones(B, bool)
    return out + mu, cert, R, R * m + B, fallback, refined

def topk_drop(q, K, V, summ, s, R):
    """Quest/MoBA-style: rank blocks by centroid score (or upper bound), attend only to top-R blocks."""
    m, B = summ['m'], summ['B']
    a = s * summ['c'] @ q
    ub = a + eta_bounds(q, summ, s)['box']           # Quest-like upper bound
    idx = np.argsort(-ub)[:R]
    Kb = K[:B*m].reshape(B, m, -1)[idx].reshape(-1, K.shape[1])
    Vb = V[:B*m].reshape(B, m, -1)[idx].reshape(-1, V.shape[1])
    o, _ = exact_attention(q, Kb, Vb, s)
    return o

# ----------------------------------------------------------------------------- data generators
def gen_gaussian(n, d, dv, rng, temp=1.0):
    K = rng.standard_normal((n, d)) * temp; V = rng.standard_normal((n, dv)); Q = rng.standard_normal((64, d)) * temp
    return Q, K, V

def gen_clustered(n, d, dv, rng, m, spread=0.3, temp=2.0):
    B = n // m
    centers = rng.standard_normal((B, d)) * temp
    K = np.repeat(centers, m, 0) + spread * rng.standard_normal((n, d))
    vc = rng.standard_normal((B, dv))
    V = np.repeat(vc, m, 0) + 0.3 * rng.standard_normal((n, dv))
    Q = centers[rng.integers(0, B, 64)] + 0.5 * rng.standard_normal((64, d))
    return Q, K, V

def smooth_field(H, W, c, rng, ls):
    from scipy.ndimage import gaussian_filter
    f = rng.standard_normal((c, H, W))
    f = np.stack([gaussian_filter(x, ls) for x in f])
    f /= f.reshape(c, -1).std(1)[:, None, None] + 1e-8
    return f

def gen_image_like(H, W, d, dv, rng, win=8, temp=1.0):
    """Feature map of a 'foot photo': smooth skin field + background + a lesion blob with sharp boundary.
    Tokens are ordered by non-overlapping win x win spatial windows (blocks = windows)."""
    c = 48
    skin = smooth_field(H, W, c, rng, ls=6)
    lesion = smooth_field(H, W, c, rng, ls=2) + 2.0 * rng.standard_normal((c, 1, 1))
    bg = smooth_field(H, W, c, rng, ls=10) + 1.5 * rng.standard_normal((c, 1, 1))
    yy, xx = np.mgrid[0:H, 0:W]
    foot = ((yy - H/2)**2 / (0.42*H)**2 + (xx - W/2)**2 / (0.3*W)**2) < 1
    cy, cx = H*0.55 + rng.uniform(-3, 3), W*0.5 + rng.uniform(-3, 3)
    rad = 0.12 * min(H, W) * (1 + 0.25*np.sin(np.arctan2(yy-cy, xx-cx)*5 + rng.uniform(0, 6)))
    les = ((yy-cy)**2 + (xx-cx)**2) < rad**2
    F = np.where(foot, skin, bg)
    F = np.where(les, lesion, F)
    F = F + 0.1 * rng.standard_normal(F.shape)
    X = F.reshape(c, -1).T                                    # (HW, c)
    # random 1x1 projections (untrained attention head), LayerNorm-ish scaling
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Wq = rng.standard_normal((c, d)) / math.sqrt(c) * temp
    Wk = rng.standard_normal((c, d)) / math.sqrt(c) * temp
    Wv = rng.standard_normal((c, dv)) / math.sqrt(c)
    Qf, Kf, Vf = X @ Wq, X @ Wk, X @ Wv
    # reorder tokens into window-major order
    idx = np.arange(H*W).reshape(H, W)
    idx = idx.reshape(H//win, win, W//win, win).transpose(0, 2, 1, 3).reshape(-1)
    lab = les.reshape(-1)[idx]
    region = np.where(les, 2, np.where(foot, 1, 0)).reshape(-1)[idx]   # 0 bg, 1 skin, 2 lesion
    boundary = np.zeros_like(les)
    from scipy.ndimage import binary_dilation, binary_erosion
    boundary = binary_dilation(les, iterations=2) & ~binary_erosion(les, iterations=2)
    return Qf[idx], Kf[idx], Vf[idx], lab, boundary.reshape(-1)[idx], region

# ----------------------------------------------------------------------------- experiments
def exp_T1(rng, trials):
    """Block remainder bounds: never violated? how tight? which eta bound is best?"""
    d, dv, m = 64, 64, 64
    s = 1 / math.sqrt(d)
    viol = {k: 0 for k in ['Z','N','Z0','N0','ZS','NS','ZH','NH','Z0S','N0S','ZSa','NSa','ZHa','NHa']}; ratios = {k: [] for k in viol}
    rad = {k: [] for k in viol}            # certified radius relative to |Z_b| or ||N_b||
    bins = [0, 0.25, 0.5, 1, 2, 4, np.inf]; binned = {k: [[] for _ in bins[:-1]] for k in viol}
    err2 = []; err0 = []; errS = []; errH = []; err0S = []; errSa = []; errHa = []
    eta_ratio = {k: [] for k in ['ball', 'box', 'pcabox', 'best']}
    for t in range(trials):
        spread = 10 ** rng.uniform(-1.5, 0.3)
        temp = 10 ** rng.uniform(-0.3, 0.5)
        K = rng.standard_normal(d) * temp + spread * rng.standard_normal((m, d)) * (rng.uniform(0.2, 1.5, d))
        V = rng.standard_normal(dv) + rng.uniform(0.1, 1.0) * rng.standard_normal((m, dv))
        q = rng.standard_normal(d) * temp
        summ = block_summaries(K, V, m, mu=np.zeros(dv), r=8)
        x = s * (K - summ['c'][0]) @ q
        true_eta = np.abs(x).max()
        eb = eta_bounds(q, summ, s)
        for k in eta_ratio: eta_ratio[k].append(eb[k][0] / max(true_eta, 1e-12))
        Zt = np.exp(x).sum(); Nt = np.exp(x) @ (V)
        for order, tag in [(2, ''), (0, '0'), ('sandwich', 'S'), ('hybrid', 'H'), ('0S', '0S'), ('sandwich_a', 'Sa'), ('hybrid_a', 'Ha')]:
            a, zh, nh, eZ, eN, _ = aera_estimate(q, summ, s, order=order)
            ez = abs(Zt - zh[0]); en = np.linalg.norm(Nt - nh[0])
            if ez > eZ[0] * (1 + 1e-9) + 1e-9: viol['Z' + tag] += 1
            if en > eN[0] * (1 + 1e-9) + 1e-9: viol['N' + tag] += 1
            bi = int(np.searchsorted(bins, true_eta, side='right') - 1)
            if ez > 1e-10: ratios['Z' + tag].append(eZ[0] / ez); binned['Z' + tag][bi].append(eZ[0] / ez)
            if en > 1e-10: ratios['N' + tag].append(eN[0] / en); binned['N' + tag][bi].append(eN[0] / en)
            rad['Z' + tag].append(eZ[0] / Zt); rad['N' + tag].append(eN[0] / max(np.linalg.norm(Nt), 1e-300))
            {2: err2, 0: err0, 'sandwich': errS, 'hybrid': errH, '0S': err0S, 'sandwich_a': errSa, 'hybrid_a': errHa}[order].append(en / max(np.linalg.norm(Nt), 1e-12))
    med = lambda a: float(np.median(a)) if len(a) else float('nan')
    return dict(trials=trials, violations=viol,
                tightness_median={k: med(v) for k, v in ratios.items()},
                tightness_p90={k: float(np.percentile(v, 90)) for k, v in ratios.items() if v},
                rel_err_N_median=dict(order2=med(err2), order0=med(err0), sandwich=med(errS), hybrid=med(errH), order0S=med(err0S), sandwich_a=med(errSa), hybrid_a=med(errHa)),
                rel_radius_median={k: med(v) for k, v in rad.items()},
                eta_bins=[f'[{bins[i]},{bins[i+1]})' for i in range(len(bins)-1)],
                tightness_median_by_eta={k: [med(b) for b in v] for k, v in binned.items()},
                count_by_eta=[len(b) for b in binned['NH']],
                eta_bound_over_true_median={k: med(v) for k, v in eta_ratio.items()})

def exp_T2(rng, kind, n_inst, taus, m=64, d=32, dv=32, lowrank=False, r=8):
    s = 1 / math.sqrt(d)
    res = []
    for inst in range(n_inst):
        if kind == 'gaussian':
            Q, K, V = gen_gaussian(4096, d, dv, rng, temp=1.5); lab = None
        elif kind == 'clustered':
            Q, K, V = gen_clustered(4096, d, dv, rng, m); lab = None
        else:
            Qall, K, V, lab, bnd, region = gen_image_like(64, 64, d, dv, rng, win=8, temp=1.5)
            mixed = np.array([len(set(region[b*m:(b+1)*m])) > 1 for b in range(len(K)//m)])
            sel = rng.choice(len(Qall), 128, replace=False)
            Q = Qall[sel]; lab_q = lab[sel]; bnd_q = bnd[sel]
        mu = V.mean(0)
        summ = block_summaries(K, V, m, mu, r=r)
        summ['Uinf'] = np.linalg.norm(V - mu, axis=1).max()
        for tau_rel in taus:
            tau = tau_rel * np.linalg.norm(V - mu, axis=1).mean()   # tolerance relative to typical value norm
            for qi, q in enumerate(Q):
                o_ex, _ = exact_attention(q, K, V, s)
                for order in (0, '0S', 2, 'sandwich', 'hybrid', 'sandwich_a', 'hybrid_a'):
                    o, cert, R, qk, fb, refined = aera_attention(q, K, V, summ, s, mu, tau, order=order, lowrank=lowrank)
                    err = np.linalg.norm(o - o_ex)
                    row = dict(kind=kind, tau_rel=tau_rel, order=str(order), err=err, cert=cert, R=R, B=summ['B'],
                               qk_frac=qk / len(K), fallback=fb, violated=bool(err > max(cert, 0) * (1 + 1e-6) + 1e-9 and not fb))
                    if kind == 'image':
                        row.update(lesion=bool(lab_q[qi]), boundary=bool(bnd_q[qi]),
                                   ref_mixed=float(refined[mixed].mean()) if mixed.any() else float('nan'),
                                   ref_pure=float(refined[~mixed].mean()) if (~mixed).any() else float('nan'),
                                   frac_mixed=float(mixed.mean()))
                    res.append(row)
    return res

def exp_equal_budget(rng, kind, n_inst, budgets, m=64, d=32, dv=32):
    """Same number of exactly-computed blocks R for: top-k drop (Quest-like), zero-order compensation, AERA order-2."""
    s = 1 / math.sqrt(d)
    out = []
    for inst in range(n_inst):
        if kind == 'gaussian':
            Q, K, V = gen_gaussian(4096, d, dv, rng, temp=1.5)
        elif kind == 'clustered':
            Q, K, V = gen_clustered(4096, d, dv, rng, m)
        else:
            Qall, K, V, _, _, _ = gen_image_like(64, 64, d, dv, rng, win=8, temp=1.5)
            Q = Qall[rng.choice(len(Qall), 128, replace=False)]
        mu = V.mean(0)
        summ = block_summaries(K, V, m, mu, r=8); summ['Uinf'] = np.linalg.norm(V - mu, axis=1).max()
        vn = np.linalg.norm(V - mu, axis=1).mean()
        for R in budgets:
            for q in Q:
                o_ex, _ = exact_attention(q, K, V, s)
                e_top = np.linalg.norm(topk_drop(q, K, V, summ, s, R) - o_ex) / vn
                o0, c0, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order=0, budget=R)
                o2, c2, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order=2, budget=R)
                oS, cS, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order='sandwich', budget=R)
                oH, cH, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order='hybrid', budget=R)
                o0S, c0S, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order='0S', budget=R)
                oSa, cSa, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order='sandwich_a', budget=R)
                oHa, cHa, *_ = aera_attention(q, K, V, summ, s, mu, tau=None, order='hybrid_a', budget=R)
                out.append(dict(kind=kind, R=R, B=summ['B'], topk=e_top, zero_order=np.linalg.norm(o0 - o_ex) / vn,
                                aera2=np.linalg.norm(o2 - o_ex) / vn, aeraS=np.linalg.norm(oS - o_ex) / vn,
                                aeraH=np.linalg.norm(oH - o_ex) / vn, cert2=c2 / vn, cert0=c0 / vn, certS=cS / vn,
                                certH=cH / vn, cert0S=c0S / vn, aeraSa=np.linalg.norm(oSa - o_ex) / vn,
                                aeraHa=np.linalg.norm(oHa - o_ex) / vn, certSa=cSa / vn, certHa=cHa / vn))
    return out

def summarize_T2(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows: g[(r['kind'], r['tau_rel'], r['order'])].append(r)
    table = []
    for (kind, tau, order), rs in sorted(g.items()):
        errs = np.array([r['err'] for r in rs]); certs = np.array([r['cert'] for r in rs])
        nf = [r for r in rs if not r['fallback']]
        tight = np.array([r['cert'] / r['err'] for r in nf if r['err'] > 1e-12])
        corr = float(np.corrcoef(np.log([r['cert'] + 1e-30 for r in nf]), np.log([r['err'] + 1e-30 for r in nf]))[0, 1]) if len(nf) > 5 else float('nan')
        t = dict(kind=kind, tau_rel=tau, order=order, n=len(rs), violations=sum(r['violated'] for r in rs),
                 fallback_rate=float(np.mean([r['fallback'] for r in rs])),
                 qk_frac_mean=float(np.mean([r['qk_frac'] for r in rs])),
                 refined_frac_mean=float(np.mean([r['R'] / r['B'] for r in rs])),
                 max_err_over_tau=None, tight_median=float(np.median(tight)) if len(tight) else float('nan'),
                 spearman_like_logcorr=corr)
        if kind == 'image':
            for key in ('boundary', 'lesion'):
                a = [r['R'] / r['B'] for r in rs if r.get(key)]; b = [r['R'] / r['B'] for r in rs if not r.get(key)]
                t[f'refined_frac_{key}'] = float(np.mean(a)) if a else float('nan')
                t[f'refined_frac_not_{key}'] = float(np.mean(b)) if b else float('nan')
            t['block_refined_mixed'] = float(np.nanmean([r['ref_mixed'] for r in rs]))
            t['block_refined_pure'] = float(np.nanmean([r['ref_pure'] for r in rs]))
            t['frac_mixed_blocks'] = float(np.mean([r['frac_mixed'] for r in rs]))
        table.append(t)
    return table

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'results'))
    ap.add_argument('--t1', type=int, default=100000)
    ap.add_argument('--inst', type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(1234)
    t0 = time.time()
    r1 = exp_T1(rng, args.t1)
    print('T1', json.dumps(r1, indent=1), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(r1, open(os.path.join(args.out, 'T1_block_remainder.json'), 'w'), indent=1)

    taus = [0.003, 0.01, 0.03, 0.1]
    rows = []
    for kind in ('gaussian', 'clustered', 'image'):
        rows += exp_T2(rng, kind, args.inst, taus)
        print('T2 done', kind, f'{time.time()-t0:.0f}s', flush=True)
    tab = summarize_T2(rows)
    for t in tab: print(json.dumps(t), flush=True)
    json.dump(tab, open(os.path.join(args.out, 'T2_certificate.json'), 'w'), indent=1)

    eb = []
    for kind in ('gaussian', 'clustered', 'image'):
        eb += exp_equal_budget(rng, kind, args.inst, budgets=[2, 4, 8, 16])
    import collections
    g = collections.defaultdict(list)
    for r in eb: g[(r['kind'], r['R'])].append(r)
    eqb = []
    for (kind, R), rs in sorted(g.items()):
        eqb.append(dict(kind=kind, R=R, B=rs[0]['B'], **{k: float(np.median([r[k] for r in rs])) for k in ('topk', 'zero_order', 'aera2', 'aeraS', 'aeraH', 'aeraSa', 'aeraHa', 'cert0', 'cert0S', 'cert2', 'certS', 'certH', 'certSa', 'certHa')}))
        print(json.dumps(eqb[-1]), flush=True)
    json.dump(eqb, open(os.path.join(args.out, 'T3_equal_budget.json'), 'w'), indent=1)
    print(f'total {time.time()-t0:.0f}s')

if __name__ == '__main__':
    main()
