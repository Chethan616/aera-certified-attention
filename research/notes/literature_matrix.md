# Literature matrix — efficient / certified attention (for AERA)

Compiled 2026-12-02 from the 57 PDFs in `D:\CAP\papers` (text extracted to `notes/text/`).
Guarantee legend: **none** · **spec** (spectral/Frobenius norm on the whole matrix, offline analysis) · **prob** ((ε,δ) probabilistic per query) · **det-all** (deterministic, but needs all n scores) · **det-sum** (deterministic, computed from summaries only) · **avg** (MSE / average bound under assumptions).

## Closest prior art (read in detail)

### PISA — Li et al., NeurIPS 2026 (arXiv 2602.01077) — CLOSEST
- **Mechanism.** "Exact-or-approximate": selected (critical) blocks are computed exactly; unselected blocks are approximated with a Taylor expansion around block centroids. In practice it uses **block-wise zero-order** plus **global first-order** terms (one shared H̄ instead of per-block H_j), fused into a single online-softmax kernel.
- **Theory.** Thm C.1 ("Sharp Total Error"): ‖ô−o‖ ≤ (C_v e^{η} S₂ + ‖q R‖)/D̂. It uses 0 ≤ e^x−1−x ≤ ½e^{η}x², with η = max |δ| over the *actual* centred scores and S₂ = Σ α δ².
- **Gaps.**
  - The bound is an offline analysis, not a runtime selection signal; selection is by score.
  - η is defined from actual scores, not summaries.
  - The e^{η} factor makes the bound loose. Our measurements show a median of 15–20× and a heavy tail.
  - There is no fallback and no end-to-end guarantee.
- **Results.** 1.91× (Wan2.1), 2.57× (Hunyuan-Video), training-free.

### SVG-EAR — Zhou et al., ECCV 2026 (arXiv 2603.08982)
- **Mechanism.** Semantic k-means clustering of Q and K, then centroid ("parameter-free linear") compensation for skipped blocks. Error-aware routing: a probe estimates each block's compensation error, and blocks with the highest error/cost are computed exactly.
- **Theory.** Prop 4.1: a Frobenius/MSE bound on the attention map, assuming the mask "does not significantly perturb the normalisers". It is not per query and not certified.
- **Gap.** Routing uses an *estimated* error, so there is no guarantee that a skipped block is safe.

### MuSe — Mitchell et al., 2025 (arXiv 2509.10406)
- **Mechanism.** Separate k-means of queries and keys. Monopole (centroid) summaries plus exact retrieval of (cluster, block) pairs. Appendix B derives a **dipole correction** with Cov(v,k) and the next term ½ q̃ᵀ Skew(v,k,k) q̃.
- **Theory.** Error controlled by a product of within-cluster traces (Cauchy–Schwarz), an average-case argument.
- **Gaps.** The dipole is not used in the main method ("retrieval gives larger gains"), and there is no runtime certificate.
- **Implication for AERA.** The *multipole expansion itself is prior art*; our novelty must sit in the certification.

### vAttention — Desai et al., ICLR 2026 (arXiv 2510.05688)
- **Mechanism.** Deterministic sink + window + top-k, plus an adaptive uniform sample of the residual. Numerator and denominator are estimated with CLT-based sample sizes.
- **Guarantee.** prob, (ε, δ) relative error. In practice only the denominator is controlled (a relaxation).
- **Gaps.** Probabilistic; sampling variance; the guarantee relies on CLT approximations.

### Certified Sparse Attention via Perturbed Retrieval — Li et al., 2026 (arXiv 2610.24991)
- **Mechanism.** Exp(1) perturbations turn thresholding into proportional sampling. Nested geometric thresholds give a Horvitz–Thompson estimate with anytime-valid confidence bounds; each head stops when its certificate meets ε.
- **Guarantee.** prob (fails with probability ≤ δ). Reads O(ε⁻² log 1/δ) values, which is optimal for adaptive *sampling* methods.
- **Gap.** Probabilistic. Its deterministic 4-bit scan "reads every key".

### Top-k TV theory — Tzachristas et al., 2025 (arXiv 2512.07647)
- TV(P, P̂) equals the discarded tail mass. The output error factorises exactly: ‖Attn − Attn_k‖ = TV · ‖μ_tail − μ_head‖.
- Certified Δk-search / MC-search.
- **Guarantee.** det-all: needs the ordered logits, i.e. all n scores.
- Reports 2–4× fewer *scored* keys on BERT (the abstract also mentions 224× on synthetic long-context logits).

### Efficiently Approximating Attention Is Hard — Haverbeck et al., 2026 (arXiv 2609.37261)
- Under standard fine-grained complexity assumptions, **no truly subquadratic algorithm approximates attention with any nontrivial additive or relative guarantee uniformly over all inputs**. This holds even after polynomial preprocessing of the KV cache.
- **Implication.** AERA must be *instance-adaptive*: always sound (exact fallback) and cheap only on structured inputs. A worst-case speed-up claim is impossible.

### Conic Certification of Transformer Attention — Ataei, 2026 (arXiv 2611.00585)
- This is verification of an attention head under input perturbations, not approximation.
- Shows the hardness comes from the bilinear interaction of a *varying query* with keys: NP-hard over boxes, but tractable for a fixed query. An exponential-cone moment relaxation gives error quadratic in the radius.
- **Implication.** Tile-shared certificates (a varying query inside a tile) are the hard case. Per-query certificates (fixed q) are tractable, which supports our design.

### Quest — Tang et al., ICML 2024 (arXiv 2406.10774)
- Per-page channel-wise min/max of keys gives the upper bound Σ_i max(q_i·min_i, q_i·max_i) on q·k. Top-K pages are attended; the rest are **dropped**.
- 7.03× self-attention speed-up at 32K. Guarantee: none on the output.
- **Gap.** The bound is used only for ranking, not to certify the output.

## Full matrix

| Paper | Year/venue | Family | Exact on selected? | Rest of keys | Guarantee | Scores all keys to certify? | Training-free? | Domain |
|---|---|---|---|---|---|---|---|---|
| Transformer | 2017 NeurIPS | exact | – | – | exact | – | – | NLP |
| FlashAttention 1/2/3 | 2022–24 | exact, IO-aware | all | – | exact | – | yes | any |
| Performer | 2021 ICLR | kernel/linear | no | random features | unbiased only | no | no | any |
| Linformer | 2020 | low-rank | no | projection | none | – | no | NLP |
| Nyströmformer | 2021 AAAI | low-rank | no | landmarks | none | – | no | NLP |
| Reformer | 2020 ICLR | LSH sparse | buckets | dropped | none | no | no | NLP |
| Scatterbrain | 2021 NeurIPS | sparse+low-rank | LSH set | low-rank | unbiased, variance analysis | no | yes/no | NLP, vision |
| Clustered attention | 2020 NeurIPS | query clustering | top-k per cluster | centroid | analysis | no | yes | speech, NLP |
| Routing Transformer | 2021 TACL | k-means routing | cluster | dropped | none | no | no | NLP, vision |
| Landmark attention | 2023 NeurIPS | block retrieval | retrieved blocks | dropped | none | no | no | NLP |
| NSA | 2025 ACL | trainable sparse | selected + window | compressed tokens | none | no | no (native) | NLP |
| MoBA | 2025 | block gating | top-k blocks | dropped | none | no | no | NLP |
| Quest | 2024 ICML | query-aware pages | top-K pages | dropped | none (bound only ranks) | no | yes | NLP |
| SpargeAttn | 2025 ICML | block prediction | predicted | dropped | none | no | yes | vision, video, NLP |
| XAttention | 2025 ICML | antidiagonal scoring | selected | dropped | none | partial | yes | NLP, video |
| MInference | 2024 NeurIPS | pattern sparse | pattern | dropped | none | partial | yes | NLP |
| BiFormer | 2023 CVPR | region routing | top-k regions | dropped | none | no | no | vision |
| Twilight | 2025 NeurIPS | top-p | top-p set | dropped | (1−p)‖V‖ given p | **yes** (needs mass) | yes | NLP |
| Double-P | 2026 | hierarchical top-p | refined tokens | centroid estimate | top-p (estimated) | no | yes | NLP |
| MagicPIG | 2025 ICLR | LSH sampling | sampled | IS estimate | unbiased | no | yes | NLP |
| PISA | 2026 NeurIPS | compensated | critical blocks | Taylor 0/1 order | spec-like analysis (Thm C.1) | analysis needs actual η | yes | video, image |
| SPLA | 2026 | compensated | Taylor-2 selection | residual linear attn | none | no | no (cont. pretrain) | NLP |
| SVG-EAR | 2026 ECCV | compensated + error routing | high error/cost | centroid | avg (Prop 4.1) | no (probe) | yes | video |
| Ride the Wave (PASA) | 2026 | compensated, video | budgeted | grouped approx. | none | no | yes | video |
| Log-linear block sparse | 2026 | hierarchical top-k | selected | dropped | none | no | no | NLP |
| Fast Multipole Attention | 2023/25 | multilevel | near field | coarse multipole | none (complexity only) | no | no | NLP, vision |
| FMMformer | 2021 NeurIPS | banded + low-rank | band | low-rank | none | no | no | NLP |
| H-Transformer-1D | 2021 ACL | H-matrix | diagonal blocks | hierarchical low-rank | none | no | no | NLP |
| MuSe | 2025 | multipole | retrieved | monopole (+ dipole option) | avg | no | yes (drop-in) | NLP |
| HyperAttention | 2024 ICLR | sampling + LSH | heavy entries | sampled | spec (stable rank) | no | yes | NLP |
| KDEformer | 2023 ICML | KDE sampling | – | sampled | spec | no | yes | NLP, vision |
| WildCat | 2026 | low-rank | – | low-rank | near-optimal LRA | no | yes | NLP |
| Support Basis | 2025 | split large/small entries | large entries | polynomial | spec-type | no | yes | NLP |
| Alman & Song (bounded entries) | 2023 NeurIPS | theory | – | polynomial | lower + upper bounds | – | – | theory |
| vAttention | 2026 ICLR | top-k + sampling | sink/window/top-k | sampled | **prob** (ε,δ) | no | yes | NLP |
| Top-k TV theory | 2025 | certified top-k | top-k | dropped | **det-all** | **yes** | yes | NLP |
| Certified Sparse (Perturbed Retrieval) | 2026 | certified sampling | threshold | HT estimate | **prob** | no (det. variant: yes) | yes | NLP |
| Conic Certification | 2026 | verification | – | – | worst case under perturbation | – | – | NLP |
| Approximating attention is hard | 2026 | lower bounds | – | – | impossibility (uniform) | – | – | theory |
| Lipschitz of self-attention | 2021 ICML | theory | – | – | DP-attention not globally Lipschitz | – | – | theory |
| Robustness verification for Transformers | 2020 ICLR | bound propagation | – | – | certified bounds | – | – | NLP |
| CBAM / SE / ECA | 2018–20 | channel(+spatial) gating | – | – | – | – | – | vision |
| Attention U-Net | 2018 MIDL | gating in skips | – | – | – | – | – | medical |
| Swin | 2021 ICCV | window attention | window | dropped | none | – | no | vision |
| SegFormer | 2021 NeurIPS | spatial-reduction attention | – | pooled K/V | none | – | no | vision |
| EfficientViT | 2023 ICCV | ReLU linear attention | – | – | none | – | no | vision |
| Agent attention | 2024 ECCV | agent tokens | – | – | none | – | no | vision |
| BRAU-Net++ | 2024 | BiFormer U-Net | top-k regions | dropped | none | – | no | medical |
| MobileNetV3 / U-Net | 2015–19 | backbones | – | – | – | – | – | vision / medical |
| DFUC2022 summary / dataset / HarDNet-DFUS / Yap MedIA 2024 | 2022–24 | application | – | – | – | – | – | DFU segmentation |

## Patterns observed
1. **Every training-free method that compensates instead of dropping (PISA, SVG-EAR, Double-P, MuSe) beats keep-or-drop at the same budget.** Our own sanity check agrees: at R = 2 of 64 blocks on image-like data, top-k-drop error is 0.81, zero-order compensation 0.05, and second-order 0.018.
2. **No method uses a *sound* bound to drive selection.** Selection is by score (PISA, Quest, MoBA), by estimated error (SVG-EAR), or by top-p mass estimated from centroids (Double-P). The only deterministic certificates (Top-k TV, the 4-bit scan in 2610.24991) require scoring every key.
3. **Certified methods are probabilistic** (vAttention, perturbed retrieval). Their guarantees fail with probability δ and do not compose across layers without union bounds.
4. **The bounds in compensation papers inherit e^{η}** from the Lagrange remainder (PISA Thm C.1). They are loose exactly in the regime that matters, where blocks have large spread.
5. **No paper carries per-layer attention approximation error through to the task output** (for example "this pixel's class is provably the same as the exact model's").
6. **Hardness (2609.37261)** means any honest claim must be instance-adaptive with a fallback.
7. **Vision-specific.** Spatial blocks of natural-image features are smooth inside homogeneous regions (skin, background), so blocks there have low spread. Spread concentrates at boundaries. No paper exploits the certificate as an interpretable map in medical imaging.
8. **All methods are training-free retrofits *or* trained-sparse (NSA, MoBA) without certificates.** None trains the representation so that its certificates are *tight*.
