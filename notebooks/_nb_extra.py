"""Notebooks 02-05 (registered into _build.NB)."""
from _build import NB, SETUP, code, md

COMMON = code('''
sys.path.insert(0, os.path.abspath('../scripts'))
from common import load_model, capture, dataset_of
from aera.data import load
RUNS = os.path.abspath('../runs')
MODELS = [m for m in ['mnist_T0', 'mnist_T1', 'mnist_T2', 'fashion_T0', 'fashion_T1', 'fashion_T2'] if os.path.exists(os.path.join(RUNS, m, 'model.pt'))]
def regime(name): return name.split('_', 1)[1]
print('models found:', MODELS)
''')

# =====================================================================================
NB['02_training_certvit'] = [
    md('''
# 02 · Training CertViT: exact, certificate loss, block-coherence loss

**Model (135 k parameters).** 32×32 input (MNIST / Fashion-MNIST padded from 28×28) → two 3×3 conv
layers (receptive field 5×5) → **1024 tokens** of width 64 in Morton (Z-) order with learned positions →
one pre-LN transformer block (4 heads, $d_h=16$, MLP ×2) → a final pre-LN attention layer without MLP →
mean pool → BatchNorm → linear classifier. Everything after the final attention is affine at
inference, which is what makes the decision certificate in notebook 04 exact.

**Regimes.**
* **T0**: ordinary training with exact attention.
* **T1** (certificate loss): the same, plus $\\lambda\\,\\mathbb E_q\\log(1+\\Psi_q(\\emptyset)/\\tau_{\\rm ref})$ with
  $\\lambda=0.1$, $\\tau_{\\rm ref}=0.01$, where $\\Psi_q(\\emptyset)$ is the AERA certificate of the *summary-only* answer
  for query $q$ (no block read exactly), relative to the mean value norm, on 8×8 windows ($m=64$), for 64
  random queries per image, head and layer.
* **T2** (block-coherence loss): the same, plus $\\lambda\\,\\mathbb E_q\\,W_q/T_q$ with $\\lambda=1$, where $T_q$ is the
  variance of the query's logits over all keys and $W_q$ the part of it inside the 8×8 blocks. The ratio
  does not change when the logits are scaled, so it cannot be lowered by switching attention off.

Training always uses exact attention; the extra term only shapes the keys and queries. All runs: CPU,
2 epochs, AdamW (lr 2e-3, wd 0.05, cosine, 100 warm-up steps), batch 64, random ±2 px shifts, seed 0.
Both regulariser values are logged in the T2 runs; $\\Psi$ is logged in every run.
'''),
    SETUP, COMMON,
    code('''
rows, logs = [], {}
for m in MODELS:
    lg = json.load(open(os.path.join(RUNS, m, 'train_log.json'))); logs[m] = lg
    last = lg['steps'][-5:]
    rows.append(dict(model=m, dataset=dataset_of(m), lam=lg['args']['lam'], params=lg['params'],
                     test_acc=lg['test_acc'], test_loss=lg['test_loss'],
                     final_psi_rel=0.01 * (math.exp(np.mean([r['reg'] for r in last])) - 1),
                     final_coherence=np.mean([r['coh'] for r in last]) if 'coh' in last[-1] else np.nan,
                     train_min=lg['train_time_s'] / 60))
train_df = pd.DataFrame(rows).set_index('model'); train_df
'''),
    md('''
`final_psi_rel` is the typical summary-only certificate at the end of training, as a fraction of
the mean value norm: the error AERA could *prove* without reading a single key individually.
`final_coherence` is the within-block share $W/T$ on training batches; MNIST T0 and T1 were trained before
it was logged, so they have no value and no curve in the right-hand panel.
'''),
    code('''
dsets = sorted(set(dataset_of(m) for m in MODELS))
fig, axes = plt.subplots(len(dsets), 3, figsize=(12, 3.0 * len(dsets)), squeeze=False)
for i, ds in enumerate(dsets):
    for m in [m for m in MODELS if dataset_of(m) == ds]:
        st = logs[m]['steps']; x = [r['step'] for r in st]
        col = C[regime(m)]
        axes[i, 0].plot(x, [r['ce'] for r in st], color=col, label=LABEL[regime(m)])
        axes[i, 1].plot(x, [0.01 * (math.exp(r['reg']) - 1) for r in st], color=col, label=LABEL[regime(m)])
        if 'coh' in st[-1]:
            axes[i, 2].plot(x, [r['coh'] for r in st], color=col, label=LABEL[regime(m)])
    axes[i, 0].set(yscale='log', xlabel='step', ylabel='train cross-entropy', title=f'{ds}: task loss')
    axes[i, 1].set(yscale='log', xlabel='step', ylabel='Psi_rel (summary-only certificate)', title=f'{ds}: certificate of the coarse pass')
    axes[i, 2].set(xlabel='step', ylabel='W/T (within-block share)', ylim=(0, 1), title=f'{ds}: block coherence W/T')
    axes[i, 1].legend()
plt.tight_layout(); savefig(fig, 'nb02_training'); plt.show()
'''),
    md('''
## Does the model still use its attention?

A regulariser can make certification cheap in a useless way: if every key gets the same score, attention
is a plain average and the summary certifies it exactly. We therefore replace the final attention by
uniform attention (mean of the values) and by zero, and measure test accuracy on 2000 images, together
with the entropy of the final layer's attention divided by its maximum $\\ln 1024$ (1 means uniform) and
the block-coherence ratio $W/T$ of the final layer on 8×8 windows (0 means scores constant inside every window).
'''),
    code('''
import torch.nn.functional as F
from aera.regularizer import block_coherence
abl = []
for m in MODELS:
    model = load_model(m); x, y = load(dataset_of(m), False); x, y = x[:2000], y[:2000]
    res, ent, coh = {}, [], []
    with torch.no_grad():
        for name in ('exact', 'uniform', 'zero'):
            correct = 0
            for i in range(0, len(x), 250):
                t = model.trunk(x[i:i+250]); q, k, v = model.final_qkv(t)
                if name == 'exact':
                    o = F.scaled_dot_product_attention(q, k, v)
                    if i < 1000:   # 16 images per batch: a full 1024 x 1024 attention matrix per head is large
                        qs_, ks_ = q[:16], k[:16]
                        p_ = torch.softmax(qs_ @ ks_.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1)
                        ent.append((-(p_ * torch.log(p_.clamp_min(1e-30))).sum(-1) / math.log(k.shape[-2])).flatten())
                        coh.append(block_coherence(qs_, ks_, 64, 1 / math.sqrt(q.shape[-1]), n_query=256).flatten())
                        del p_
                elif name == 'uniform': o = v.mean(-2, keepdim=True).expand_as(v)
                else: o = torch.zeros_like(v)
                correct += int((model.head(t, o).argmax(1) == y[i:i+250]).sum())
            res[name] = correct / len(x)
    abl.append(dict(model=m, **{f'acc_{k}': v for k, v in res.items()}, entropy_over_max_median=float(torch.cat(ent).median()),
                    coherence_final_layer=float(torch.cat(coh).mean())))
abl_df = pd.DataFrame(abl).set_index('model')
abl_df.to_json(os.path.join(RES, 'attention_ablation.json'), orient='index', indent=1)
abl_df.round(4)
'''),
]

# =====================================================================================
NB['03_certified_attention_on_learned_features'] = [
    md('''
# 03 · Certified attention on learned features

Every attention layer of every trained model, served by AERA at a fixed tolerance
$\\tau=\\tau_{\\rm rel}\\cdot\\overline{\\|v-\\mu\\|}$ (per image and head), **all 1024 queries** and all 4 heads of
128 random test images (524 k query-head pairs per configuration and layer). Configurations: block size $m\\in\\{16,64\\}$
(4×4 and 8×8 windows; both are contiguous in Morton order), full or rank-4 summaries, AERA-T / AERA-M,
and the Taylor-remainder certificate of earlier compensated attention for comparison.

Columns: `violations` (error above the certificate, must be 0), `refined_frac` (fraction of blocks
read exactly), `mac_ratio` (all multiply-adds of AERA, coarse pass included, over exact attention),
`tight_median` (certificate / true error), `spearman` (rank correlation of certificate and true error).

Produced by `scripts/bench_attention.py`.
'''),
    SETUP, COMMON,
    code('''
E1 = []
for m in MODELS:
    p = os.path.join(RES, f'attention_{m}.json')
    if os.path.exists(p):
        r = json.load(open(p))
        for row in r['e1']: E1.append(dict(model=m, **row))
e1 = pd.DataFrame(E1)
print('queries checked (all configs):', int(e1.queries.sum()), '   violations:', int(e1.violations.sum()),
      '   largest error / tau:', round(float(e1.max_err_over_tau.max()), 4))
'''),
    code('''
key = (e1.m == 64) & (e1['rank'] == 'None')
piv = e1[key].pivot_table(index=['model', 'layer', 'mode', 'cert_style'], columns='tau_rel', values='refined_frac')
piv.round(3)
'''),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
for ax, layer in zip(axes, (0, 1)):
    for m in MODELS:
        if not m.startswith('mnist'): continue
        sub = e1[key & (e1.layer == layer) & (e1.model == m) & (e1['mode'] == 'M') & (e1.cert_style == 'sandwich')].sort_values('tau_rel')
        ax.semilogx(sub.tau_rel, sub.refined_frac, marker='o', color=C[regime(m)], label=LABEL[regime(m)] + ', AERA-M')
        sub = e1[key & (e1.layer == layer) & (e1.model == m) & (e1.cert_style == 'taylor')].sort_values('tau_rel')
        if regime(m) == 'T0':
            ax.semilogx(sub.tau_rel, sub.refined_frac, marker='s', ls='--', color=C['taylor'], label='T0, Taylor-remainder cert.')
    ax.invert_xaxis(); ax.set(xlabel='tau_rel (tighter to the right)', title=f'MNIST, attention layer {layer + 1} (m = 64)')
axes[0].set_ylabel('fraction of blocks read exactly'); axes[1].legend(fontsize=7.5)
plt.tight_layout(); savefig(fig, 'nb03_refined_vs_tau'); plt.show()
'''),
    md('''
## Cost in multiply-adds, coarse pass included

The coarse pass is not free: per block it costs about $2d+5r+r(d+d_v)$ multiply-adds at rank $r$ (more with
full $d\\times d$ moments). With $m=64$ and $d_h=16$, full moments cost 33 % of exact attention before any
refinement and rank-4 moments 13 %. At $m=16$ the full-moment coarse pass costs *more* than exact
attention; that configuration is only useful for maps, not for speed.
'''),
    code('''
cols = ['model', 'layer', 'm', 'rank', 'mode', 'tau_rel', 'refined_frac', 'coarse_only_frac', 'mac_ratio', 'tight_median', 'spearman']
sel = e1[(e1.cert_style == 'sandwich') & (e1.tau_rel.isin([0.1, 0.03, 0.01])) & (e1['mode'] == 'M')][cols]
sel.sort_values(['model', 'layer', 'm', 'rank', 'tau_rel'], ascending=[True, True, True, True, False]).reset_index(drop=True)
'''),
    md('''
## Where does AERA refine? Refinement maps

For four test digits: number of 4×4 key blocks ($m=16$, $B=64$) each query must read exactly to meet
$\\tau_{\\rm rel}=0.03$ in the final attention layer (AERA-M). Dark = more exact work. T0, T1 and T2 on the
same inputs.
'''),
    code('''
from aera import build_summaries, aera_attention, token_map
from aera.layout import block_map
mn = [m for m in MODELS if m.startswith('mnist') and regime(m) in ('T0', 'T1', 'T2')]
x, y = load('mnist', False)
ids = [3, 2, 1, 18]
fig, axes = plt.subplots(len(mn) + 1, len(ids), figsize=(2.1 * len(ids), 2.1 * (len(mn) + 1)))
for j, i in enumerate(ids):
    axes[0, j].imshow(x[i, 0], cmap='Greys'); axes[0, j].set_title(f'label {int(y[i])}'); axes[0, j].axis('off')
for r_, m in enumerate(mn):
    model = load_model(m)
    t, layers = capture(model, x[ids]); q, k, v = layers[-1]
    summ = build_summaries(k, v, 16)
    vs = (v - summ.mu.unsqueeze(-2)).norm(dim=-1).mean(-1, keepdim=True)
    res = aera_attention(q, k, v, summ, 0.25, tau=0.03 * vs, mode='M')
    Rmap = token_map(res.R.double().mean(1), 32, 32, model.perm)   # mean over heads
    for j in range(len(ids)):
        im = axes[r_ + 1, j].imshow(Rmap[j], cmap='Blues', vmin=0, vmax=summ.B)
        axes[r_ + 1, j].set_title(f'{regime(m)}: mean R = {float(Rmap[j].mean()):.1f}/{summ.B}', fontsize=8); axes[r_ + 1, j].axis('off')
fig.colorbar(im, ax=axes[1:, :].ravel().tolist(), shrink=0.6, label='blocks read exactly per query')
savefig(fig, 'nb03_maps'); plt.show()
'''),
]

# =====================================================================================
NB['04_equal_budget_and_decision_certificates'] = [
    md('''
# 04 · Equal budget comparison and certified decisions

**Part A (equal budget).** Final attention layer, the same number $R$ of key blocks read exactly by
every method, 1000 test images:
* `topk_drop`: attend only to the $R$ blocks with the largest score upper bound (Quest-style), drop the rest;
* `zero_order`: same selection, every other block replaced by its centroid term (PISA / clustered-attention style);
* `aeraT_questsel`: same selection, AERA's second-order estimate for the rest (isolates the estimator);
* `aeraT`, `aeraM`: AERA's estimate *and* AERA's certified selection.

`flip_rate` = fraction of images whose predicted class differs from the exact-attention model.

**Part B (certified decisions).** The final layer is served by AERA and refined only until the
class decision is *proved* equal to the exact model's (bound on every logit difference below the
margin). `global` allocates refinement across all (query, head, block) items with one sort;
`uniform` derives one per-query tolerance from the margin. Produced by `scripts/bench_attention.py`
and `scripts/bench_decision.py`.
'''),
    SETUP, COMMON,
    code('''
E2 = []
for m in MODELS:
    p = os.path.join(RES, f'attention_{m}.json')
    if os.path.exists(p):
        for row in json.load(open(p))['e2']: E2.append(dict(model=m, **row))
e2 = pd.DataFrame(E2)
e2b = e2[e2.method != 'exact'].copy(); e2b['R'] = e2b['R'].astype(int)
e2b[e2b.m == 64].pivot_table(index=['model', 'R'], columns='method', values='err_median').round(5)
'''),
    code('''
e2b[e2b.m == 64].pivot_table(index=['model', 'R'], columns='method', values='flip_rate').round(4)
'''),
    code('''
meths = ['topk_drop', 'zero_order', 'aeraT_questsel', 'aeraT', 'aeraM']
base = [m for m in MODELS if regime(m) == 'T0']
fig, axes = plt.subplots(1, len(base), figsize=(4.8 * len(base), 3.3), squeeze=False)
for ax, m in zip(axes[0], base):
    for meth in meths:
        sub = e2b[(e2b.model == m) & (e2b.m == 64) & (e2b.method == meth)].sort_values('R')
        ax.semilogy(sub.R / 16, sub.err_median, marker='o', color=C[meth], label=LABEL[meth])
    ax.set(xlabel='fraction of key blocks read exactly (R / B)', ylabel='median ||o - o*|| / mean ||v - mu||', title=f'{m}: error at equal budget (m = 64)')
axes[0, -1].legend(fontsize=7.5)
plt.tight_layout(); savefig(fig, 'nb04_equal_budget'); plt.show()
'''),
    md('''
## Part B: certified decisions
'''),
    code('''
E3, E4 = [], []
for m in MODELS:
    p = os.path.join(RES, f'decision_{m}.json')
    if os.path.exists(p):
        r = json.load(open(p))
        for row in r['e3']: E3.append(dict(model=m, **row))
        for row in r['e4']: E4.append(dict(model=m, **row))
e3 = pd.DataFrame(E3)
cols = ['model', 'policy', 'm', 'rank', 'mode', 'images', 'coarse_certified', 'certified', 'refined_frac_mean', 'refined_frac_median',
        'refined_frac_p90', 'mac_ratio_mean', 'iters_mean', 'all_sound', 'agreement', 'acc', 'exact_acc']
e3[cols]
'''),
    code('''
fig, axes = plt.subplots(1, len(base), figsize=(4.8 * len(base), 3.2), squeeze=False)
edges = np.linspace(0, 1, 21)
for ax, m in zip(axes[0], base):
    for pol in ('global', 'uniform'):
        row = e3[(e3.model == m) & (e3.policy == pol) & (e3.m == 64) & (e3['rank'] == 'None') & (e3['mode'] == 'T')].iloc[0]
        h = np.array(row.refined_frac_hist); h = h / h.sum()
        ax.step(edges[:-1], h, where='post', color=C[pol], label=f"{LABEL[pol]} (mean {row.refined_frac_mean:.3f})")
    ax.set(xlabel='fraction of (query, head, block) items read exactly', ylabel='share of test images', yscale='log',
           title=f'{m}: work needed to prove the decision')
    ax.legend(fontsize=7.5)
plt.tight_layout(); savefig(fig, 'nb04_decision_hist'); plt.show()
'''),
    md('''
## AERA in every layer (no decision proof)

Both attention layers served by AERA at a fixed relative tolerance. The first layer's error passes
through LayerNorm and an MLP before the final layer, which v1 does not bound, so here we only
measure agreement with the exact model.
'''),
    code('''
pd.DataFrame(E4)
'''),
]

# =====================================================================================
NB['05_long_context_decode'] = [
    md('''
# 05 · Long-context decoding: wall-clock time

The KV-cache setting: one query at a time against $n$ cached keys ($d=d_v=64$). Block summaries
($m=64$, rank 4) are built once per cache and reused by every later query. Each AERA query runs the
packed `DecodeIndex`: a few matrix-vector products over the packed summaries, a sort over $B=n/64$ blocks and
exact work only on the refined blocks. Single CPU thread, float32, median over repeats and 24
queries. When more than half the blocks would be refined, AERA switches to one dense pass.

Produced by `scripts/bench_decode.py`.
'''),
    SETUP,
    code('''
dec = pd.DataFrame(json.load(open(os.path.join(RES, 'decode_threads1.json')))['rows'])
print('violations:', int(dec.violations.sum()), 'over', int(dec.queries.sum()), 'queries')
dec[['kind', 'n', 'tau_rel', 'exact_ms', 'aera_ms', 'speedup', 'refined_frac', 'err_rel_median', 'cert_rel_median', 'build_s']].round(4)
'''),
    code('''
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
for kind in ('clustered', 'smooth', 'gaussian'):
    sub = dec[(dec.kind == kind) & (dec.tau_rel == 0.01)].sort_values('n')
    axes[0].loglog(sub.n, sub.aera_ms, marker='o', color=C[kind], label=f'AERA, {kind}')
    axes[1].semilogx(sub.n, sub.speedup, marker='o', color=C[kind], label=kind)
sub = dec[(dec.kind == 'clustered') & (dec.tau_rel == 0.01)].sort_values('n')
axes[0].loglog(sub.n, sub.exact_ms, color=TEXT2, ls='--', label='exact')
axes[0].set(xlabel='cached keys n', ylabel='ms per query', title='Latency per query (tau_rel = 0.01)')
axes[1].axhline(1, color=TEXT2, lw=1)
axes[1].set(xlabel='cached keys n', ylabel='exact time / AERA time', title='Speed-up (above 1 = AERA faster)')
axes[0].legend(fontsize=7.5); axes[1].legend(fontsize=7.5)
plt.tight_layout(); savefig(fig, 'nb05_decode'); plt.show()
'''),
    code('''
mem = dec.groupby('n')[['summary_bytes', 'kv_bytes']].first()
mem['summary_over_kv'] = mem.summary_bytes / mem.kv_bytes
mem
'''),
]

NB['05_long_context_decode'] += [
    md('''
## Real KV cache: Qwen2.5-0.5B

Qwen2.5-0.5B (24 layers, 14 query heads sharing 2 KV heads, RoPE). A 4096-token prefix of English
technical text fills the cache; the following 64 tokens are the queries, each attending to the
cached prefix. Every layer and query head is served by AERA (rank-4 and rank-8 summaries,
$m=64$ and $m=16$), with contiguous 64-token blocks (a paged cache) or a balanced PCA-tree grouping
of the keys computed once per cache. Produced by `scripts/bench_llm.py`.
'''),
    code('''
llm = {}
for m_ in (64, 16):
    p = os.path.join(RES, f'llm_qwen_m{m_}.json')
    if os.path.exists(p): llm[m_] = json.load(open(p))
tol = pd.concat([pd.DataFrame([r for r in v['summary'] if r['kind'] == 'tolerance']).assign(m=m_) for m_, v in llm.items()])
print('LLM queries checked:', int(tol.queries.sum()), '  violations:', int(tol.violations.sum()))
tol.pivot_table(index=['m', 'layout', 'rank', 'mode'], columns='tau_rel', values='refined_frac').round(4)
'''),
    code('''
eb = pd.concat([pd.DataFrame([r for r in v['summary'] if r['kind'] == 'equal_budget']).assign(m=m_) for m_, v in llm.items()])
eb.pivot_table(index=['m', 'layout'], columns='method', values='err_geomean').round(4)
'''),
    md('''
### Why the LLM cache does not certify cheaply: within-block logit spread

The certificate of a block grows like $\\varphi(\\eta)\\approx e^{\\eta}/\\eta^2$ in its logit range $\\eta$. Below we compare the
*true* within-block range $\\max_j|x_j|$ (median over query-block pairs, weighted by the block's attention
mass) across the settings of this project, and how much the summary bound overestimates it.
'''),
    code('''
sys.path.insert(0, os.path.abspath('../scripts'))
from aera.diagnostics import spread_stats
rows = []
for m_, v in llm.items():
    for r in v['summary']:
        if r['kind'] == 'spread':
            rows.append(dict(setting=f"Qwen2.5-0.5B, {r['layout']}, m={m_}", true_range_mass_weighted_median=r['true_range_mass_weighted_median'],
                             true_range_median=r['true_range_median'], bound_over_true_median=r['bound_over_true_median'],
                             top_block_mass_median=r['top_block_mass_median']))
from common import load_model, capture
from aera.data import load
for name in ('mnist_T0', 'mnist_T1', 'mnist_T2', 'fashion_T0', 'fashion_T1', 'fashion_T2'):
    if not os.path.exists(os.path.join('../runs', name, 'model.pt')): continue
    model = load_model(name); x, _ = load('fashion' if name.startswith('fashion') else 'mnist', False)
    _, layers = capture(model, x[:4]); q, k, v = layers[-1]
    st = spread_stats(q, k, v, 64, 0.25)
    rows.append(dict(setting=f'CertViT {name}, final layer, m=64', **{k_: st[k_] for k_ in ('true_range_mass_weighted_median', 'true_range_median', 'bound_over_true_median', 'top_block_mass_median')}))
g = torch.Generator().manual_seed(3)
cen = torch.randn(64, 1, 32, generator=g, dtype=torch.float64) * 2
Ks = (cen + 0.3 * torch.randn(64, 64, 32, generator=g, dtype=torch.float64)).reshape(4096, 32)
Vs = torch.randn(4096, 32, generator=g, dtype=torch.float64)
Qs = cen[torch.randint(0, 64, (64,), generator=g), 0] + 0.5 * torch.randn(64, 32, generator=g, dtype=torch.float64)
st = spread_stats(Qs, Ks, Vs, 64, 1 / math.sqrt(32))
rows.append(dict(setting='synthetic clustered keys, m=64', **{k_: st[k_] for k_ in ('true_range_mass_weighted_median', 'true_range_median', 'bound_over_true_median', 'top_block_mass_median')}))
spread = pd.DataFrame(rows).set_index('setting')
spread.to_json(os.path.join(RES, 'spread_comparison.json'), orient='index', indent=1)
spread.round(3)
'''),
    code('''
if 64 in llm:
    sp = [r for r in llm[64]['summary'] if r['kind'] == 'spread' and r['layout'] == 'contiguous'][0]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(len(sp['per_layer_mass_weighted'])), sp['per_layer_mass_weighted'], marker='o', color=SLOTS[0])
    ax.set(xlabel='layer', ylabel='true within-block logit range (nats)', title='Qwen2.5-0.5B: spread of the blocks that carry attention mass')
    plt.tight_layout(); savefig(fig, 'nb05_llm_spread'); plt.show()
'''),
]

NB['05_long_context_decode'] += [
    md('''
### Bound or keys? An oracle experiment

Two things can make a block expensive: the keys really spread (the true range $\\max_j|x_j|$ is large), or the
summary's range bound $\\eta$ overestimates that range. Because the certificate grows like $e^{\\eta}$, a bound that is
4 times too large at a true range of 6 nats costs a factor of about $e^{18}$. `scripts/probe_llm_bounds.py` replaces
$\\eta$ by the true range (still a valid bound, so the certificate stays sound, but it needs every key) and also tries
keeping 64 outlier tokens per KV head (the first 4 tokens, which hold the attention sink, and the 60 largest-norm keys)
in one block that is always read. Full moments, AERA-M.
'''),
    code('''
p = os.path.join(RES, 'llm_qwen_bounds.json')
if os.path.exists(p):
    pb = pd.DataFrame(json.load(open(p))['rows'])
    print('violations:', int(pb.violations.sum()), 'over', int(pb.queries.sum()), 'certified outputs')
    display(pb.pivot_table(index=['m', 'variant'], columns='tau_rel', values='refined_frac').round(3))
'''),
    code('''
if os.path.exists(p):
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, var in enumerate(['summary', 'summary+outliers', 'oracle_eta', 'oracle_eta+outliers']):
        r_ = pb[(pb.variant == var) & (pb.m == 16) & (pb.tau_rel == 0.1)]
        if len(r_):
            ax.plot(r_.iloc[0].per_layer, marker='o', ms=3, color=SLOTS[i], label=var)
    ax.set(xlabel='layer', ylabel='share of blocks read', ylim=(0, 1.02), title='Qwen2.5-0.5B, m = 16, tau_rel = 0.1')
    ax.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    plt.tight_layout(); savefig(fig, 'nb05_llm_oracle'); plt.show()
'''),
]
