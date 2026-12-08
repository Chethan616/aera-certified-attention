"""Builds and executes the v1 notebooks.  python notebooks/_build.py [01 02 ...]

Each notebook is defined here as a list of markdown / code cells so the notebooks stay
reproducible and diff-able; the executed .ipynb files (with outputs) are committed.
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return nbformat.v4.new_markdown_cell(s.strip('\n'))


def code(s):
    return nbformat.v4.new_code_cell(s.strip('\n'))


SETUP = code('''
import os, sys, math, json
sys.path.insert(0, os.path.abspath('..'))
import numpy as np, torch, matplotlib.pyplot as plt, pandas as pd
from aera.plotting import style, C, LABEL, SLOTS, TEXT2
style()
pd.set_option('display.precision', 4); pd.set_option('display.width', 160)
FIG = os.path.abspath('../report/figures'); os.makedirs(FIG, exist_ok=True)
RES = os.path.abspath('../results')
def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'))
''')

NB = {}

# =====================================================================================
NB['01_certificates_on_synthetic_data'] = [
    md('''
# 01 · AERA certificates on synthetic data

**What this notebook checks.** AERA approximates the blocks of keys it does not read with a
second-order summary, and attaches a *certified* bound on the error. Here we check the three
mathematical pieces on synthetic data, before any trained model is involved:

1. the **exponential sandwich** $\\varphi(-\\eta)x^2 \\le e^x-1-x \\le \\varphi(\\eta)x^2$ with $\\varphi(t)=(e^t-1-t)/t^2$;
2. **block-level soundness and tightness** of the AERA certificate against the Taylor-remainder bound
   used by earlier compensated-attention work;
3. the **output certificate with optimal one-shot selection**, and how its cost depends on how
   structured the keys are (clustered vs. smooth vs. i.i.d. Gaussian).

Notation: query $q$, keys split in blocks of $m$; for block $b$: centroid score $a_b=s\\,q^\\top c_b$,
deviations $x_j=s\\,q^\\top(k_j-c_b)$ (they sum to zero), $Q_b=\\sum_j x_j^2$, range bound $\\eta_b\\ge\\max_j|x_j|$
computed from summaries only.
'''),
    SETUP,
    code('''
from aera import build_summaries, coarse_pass, phi, aera_attention, select_by_tolerance, exact_attention
torch.set_default_dtype(torch.float64)
'''),
    md('''
## 1. The function $\\varphi$ and the width of the sandwich

$\\varphi$ is increasing, so every $x\\in[-\\eta,\\eta]$ satisfies the two-sided bound. Summed over a centred
block this gives $m+\\varphi(-\\eta)Q \\le \\sum_j e^{x_j} \\le m+\\varphi(\\eta)Q$. The plot compares the
half-width of that interval (around the Taylor-2 estimate $m+Q/2$) with the Lagrange remainder
$\\tfrac{\\eta e^{\\eta}}{6}Q$ and with the zero-order bound $\\tfrac12 e^{\\eta}Q$; all three are per unit of $Q$.
'''),
    code('''
eta = torch.linspace(0.01, 6, 300)
half_T = torch.maximum(phi(eta) - 0.5, 0.5 - phi(-eta))
taylor = eta * torch.exp(eta) / 6
zero = 0.5 * torch.exp(eta)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(torch.linspace(-6, 6, 400), phi(torch.linspace(-6, 6, 400)), color=SLOTS[0])
ax[0].set(xlabel='t', ylabel='phi(t)', title='phi(t) = (e^t - 1 - t) / t^2  is increasing')
for y, k, lab in [(half_T, 'aeraT', 'sandwich (AERA-T)'), (taylor, 'taylor', 'Lagrange remainder'), (zero, 'zero_order', 'zero-order bound')]:
    ax[1].semilogy(eta, y, color=C[k], label=lab)
ax[1].set(xlabel='range bound eta', ylabel='bound per unit Q', title='certified radius of a block estimate')
ax[1].legend()
plt.tight_layout(); savefig(fig, 'nb01_phi'); plt.show()
print('ratio Lagrange / sandwich at eta = 0.5, 1, 2, 4:',
      [round(float((eta_*math.exp(eta_)/6) / max(phi(torch.tensor(eta_)) - 0.5, 0.5 - phi(torch.tensor(-eta_)))), 2) for eta_ in (0.5, 1, 2, 4)])
'''),
    md('''
## 2. Block-level soundness and tightness (20 000 random blocks)

Random blocks with $m=64$, $d=d_v=32$; key spread and temperature are log-uniform over two orders of
magnitude, coordinates anisotropic. For each certificate we count **violations** (true error above
the certified bound; must be zero) and the **tightness** = bound / true error (1 is perfect).
'''),
    code('''
gen = torch.Generator().manual_seed(0)
T, m, d, dv = 20000, 64, 32, 32
spread = 10 ** (torch.rand(T, 1, 1, generator=gen) * 1.8 - 1.5)
temp = 10 ** (torch.rand(T, 1, 1, generator=gen) * 0.8 - 0.3)
aniso = 0.2 + 1.3 * torch.rand(T, 1, d, generator=gen)
K = torch.randn(T, 1, d, generator=gen) * temp + spread * aniso * torch.randn(T, m, d, generator=gen)
V = torch.randn(T, 1, dv, generator=gen) + torch.rand(T, 1, 1, generator=gen) * torch.randn(T, m, dv, generator=gen)
q = torch.randn(T, 1, d, generator=gen) * temp
s = 1 / math.sqrt(d)
summ = build_summaries(K, V, m, mu=torch.zeros(T, dv))
x = s * torch.einsum('tqd,tnd->tqn', q, K - summ.c)
Zt = torch.exp(x).sum(-1).squeeze(-1)
Nt = torch.einsum('tqn,tnv->tqv', torch.exp(x), V).squeeze(1)
true_eta = x.abs().amax(-1).squeeze(-1)
rows, ratios = [], {}
for name, mode, style_ in [('AERA-T (sandwich)', 'T', 'sandwich'), ('AERA-M (sandwich)', 'M', 'sandwich'),
                           ('Taylor-2 + Lagrange remainder', 'T', 'taylor'), ('zero-order + e^eta/2 bound', '0', 'taylor')]:
    cp = coarse_pass(q, summ, s, mode=mode, cert_style=style_)
    zh, eZ = cp.zhat.reshape(-1), cp.epsZ.reshape(-1)
    nh, eN = cp.nhat_blocks()[:, 0, 0], cp.epsN.reshape(-1)
    ez, en = (Zt - zh).abs(), (Nt - nh).norm(dim=-1)
    rz, rn = eZ / ez.clamp_min(1e-300), eN / en.clamp_min(1e-300)
    ratios[name] = (rz, rn)
    rows.append(dict(certificate=name, violations_Z=int((ez > eZ * (1 + 1e-9) + 1e-12).sum()),
                     violations_N=int((en > eN * (1 + 1e-9) + 1e-12).sum()),
                     tightness_Z_median=float(rz.median()), tightness_N_median=float(rn.median()),
                     rel_err_N_median=float((en / Nt.norm(dim=-1)).median())))
eta_hat = cp.eta.reshape(-1)
print(f'range bound / true max|x| (median): {float((eta_hat / true_eta).median()):.2f}')
pd.DataFrame(rows)
'''),
    md('''
Tightness depends on the spread. Binned by the true $\\max_j|x_j|$: the sandwich keeps the radius within
a small factor of the true error where blocks are hard ($\\eta\\ge1$), while the Lagrange and zero-order
bounds grow with $e^{\\eta}$.
'''),
    code('''
bins = [0, 0.25, 0.5, 1, 2, 4, 1e9]
labels = ['<0.25', '0.25-0.5', '0.5-1', '1-2', '2-4', '>4']
idx = torch.bucketize(true_eta, torch.tensor(bins[1:-1]))
tab = {}
for name, (rz, rn) in ratios.items():
    tab[name] = [float(rz[idx == i].median()) if (idx == i).any() else float('nan') for i in range(len(labels))]
tab = pd.DataFrame(tab, index=labels); tab.index.name = 'true max|x|'
tab['blocks'] = [int((idx == i).sum()) for i in range(len(labels))]
fig, ax = plt.subplots(figsize=(6, 3.2))
keys = {'AERA-T (sandwich)': 'aeraT', 'AERA-M (sandwich)': 'aeraM', 'Taylor-2 + Lagrange remainder': 'taylor', 'zero-order + e^eta/2 bound': 'zero_order'}
for name, k in keys.items():
    ax.semilogy(range(len(labels)), tab[name], marker='o', color=C[k], label=name)
ax.set_xticks(range(len(labels)), labels); ax.set(xlabel='true block spread max|x_j|', ylabel='bound / true error (Z), median', title='Certificate tightness by spread')
ax.legend(); plt.tight_layout(); savefig(fig, 'nb01_tightness'); plt.show()
json.dump(dict(bins=labels, table={k: list(map(float, tab[k])) for k in tab.columns}, overall=rows),
          open(os.path.join(RES, 'synthetic_tightness.json'), 'w'), indent=1)
tab
'''),
    md('''
## 3. Output certificate and adaptive cost

Full attention, $n=4096$ keys, $m=64$ ($B=64$ blocks), $d=d_v=32$, 64 queries per set. The tolerance is
$\\tau=\\tau_{\\rm rel}\\cdot\\overline{\\|v-\\mu\\|}$. AERA reads exactly the smallest number of blocks whose
certified surrogate meets $\\tau$ (one sort; provably optimal for the surrogate).

The three key families differ only in structure: clustered keys, a smooth sequence (AR(1), like
temporally local tokens) and i.i.d. Gaussian keys. No sub-quadratic method can certify the last
family uniformly (Haverbeck et al., 2026); AERA should therefore fall back to almost exact cost
there, and still never violate its bound.
'''),
    code('''
def family(kind, n=4096, d=32, m=64, g=None):
    if kind == 'clustered':
        cen = torch.randn(n // m, 1, d, generator=g) * 2
        K = (cen + 0.3 * torch.randn(n // m, m, d, generator=g)).reshape(n, d)
        V = (torch.randn(n // m, 1, d, generator=g) + 0.3 * torch.randn(n // m, m, d, generator=g)).reshape(n, d)
        Q = cen[torch.randint(0, n // m, (64,), generator=g), 0] + 0.5 * torch.randn(64, d, generator=g)
    elif kind == 'smooth':
        e = torch.randn(n, d, generator=g); K = torch.zeros(n, d); rho = 0.99
        for t in range(1, n): K[t] = rho * K[t - 1] + math.sqrt(1 - rho**2) * e[t]
        K = 1.5 * K; V = torch.cumsum(torch.randn(n, d, generator=g), 0) / 30
        Q = K[torch.randint(0, n, (64,), generator=g)] + 0.5 * torch.randn(64, d, generator=g)
    else:
        K, V, Q = torch.randn(n, d, generator=g) * 1.2, torch.randn(n, d, generator=g), torch.randn(64, d, generator=g) * 1.2
    return Q, K, V

g = torch.Generator().manual_seed(1)
rows = []
for kind in ('clustered', 'smooth', 'gaussian'):
    Q, K, V = family(kind, g=g)
    s = 1 / math.sqrt(K.shape[1]); summ = build_summaries(K, V, 64)
    vs = float((V - summ.mu).norm(dim=1).mean())
    for tr in (0.1, 0.03, 0.01, 0.003, 0.001):
        for mode in ('T', 'M'):
            r = aera_attention(Q, K, V, summ, s, tau=tr * vs, mode=mode)
            err = (r.out - r.exact).norm(dim=-1)
            rows.append(dict(keys=kind, tau_rel=tr, mode='AERA-' + mode, violations=int((err > r.cert * (1 + 1e-9) + 1e-12).sum()),
                             refined_frac=float(r.R.double().mean() / summ.B), max_err_over_tau=float((err / (tr * vs)).max()),
                             tight_median=float((r.cert / err.clamp_min(1e-300)).median())))
df3 = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(6, 3.2))
for kind in ('clustered', 'smooth', 'gaussian'):
    sub = df3[(df3['keys'] == kind) & (df3['mode'] == 'AERA-M')]
    ax.semilogx(sub.tau_rel, sub.refined_frac, marker='o', color=C[kind], label=kind)
ax.invert_xaxis(); ax.set(xlabel='relative tolerance tau_rel (tighter to the right)', ylabel='fraction of blocks read exactly', title='AERA-M cost adapts to key structure')
ax.legend(); plt.tight_layout(); savefig(fig, 'nb01_adaptive'); plt.show()
df3.pivot_table(index=['keys', 'mode'], columns='tau_rel', values='refined_frac').round(3)
'''),
    code('''
json.dump(df3.to_dict(orient='records'), open(os.path.join(RES, 'synthetic_families.json'), 'w'), indent=1)
print('total violations over all families, tolerances and modes:', int(df3.violations.sum()))
print('largest error / tau:', round(float(df3.max_err_over_tau.max()), 4), '(must be <= 1)')
'''),
    md('''
## 4. One-shot selection is optimal for the surrogate

The surrogate $\\Psi(E)=\\sum_{b\\notin E} g_b/D_0$ is modular in the refined set $E$, so for every budget
$R$ the top-$R$ blocks by $g_b$ minimise it. Brute force over all subsets of 10 blocks:
'''),
    code('''
import itertools
gen = torch.Generator().manual_seed(5)
worst = 0.0
for trial in range(20):
    K, V, q = torch.randn(10 * 16, 8, generator=gen) * 2, torch.randn(10 * 16, 4, generator=gen), torch.randn(1, 8, generator=gen) * 2
    cp = coarse_pass(q, build_summaries(K, V, 16), 1 / math.sqrt(8)); gb = cp.g[0]
    for R in range(11):
        best = min(sum(float(gb[i]) for i in range(10) if i not in S) for S in itertools.combinations(range(10), R))
        greedy = float(gb.sort(descending=True).values[R:].sum())
        worst = max(worst, abs(best - greedy) / max(best, 1e-300))
print('largest relative gap between greedy and brute-force optimum over 20 x 11 cases:', worst)
'''),
    md('''
## What this notebook shows

* Zero violations for every certificate, at block level (20 000 blocks) and at output level (all families, tolerances and modes).
* The sandwich certificate stays within a small factor of the true error where blocks are hard; the Lagrange and zero-order bounds lose orders of magnitude there (table above).
* Cost adapts to structure: clustered keys certify from summaries almost for free, smooth sequences need a fraction of the blocks, i.i.d. Gaussian keys fall back to nearly exact cost, as the hardness result requires.
* Greedy selection equals the brute-force optimum of the surrogate.
'''),
]


def build(name, cells, timeout=3600):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    path = os.path.join(HERE, name + '.ipynb')
    client = NotebookClient(nb, timeout=timeout, kernel_name='python3', resources={'metadata': {'path': HERE}})
    client.execute()
    nbformat.write(nb, path)
    print('wrote', path)


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    import _build as B          # the importable module holds the registry
    import _nb_extra  # noqa: F401  (registers notebooks 02-05 into B.NB)
    want = sys.argv[1:]
    for name, cells in B.NB.items():
        if not want or any(name.startswith(w) for w in want):
            B.build(name, cells)
