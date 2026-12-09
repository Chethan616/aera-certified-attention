# AERA: Adaptive Error-certified Refinement Attention (Capstone 27W18804UH02)

Team: M. Chethan Krishna (23BAI0093) · R. Phanindra Sanjay (23BCE2262) · S. Gopi Adithya Vardhan Reddy (23BAI0122)

AERA is an attention operator that reads only some blocks of keys exactly, approximates the others
from block summaries, and returns with every output a deterministic bound on its distance to exact
softmax attention. If the bound cannot be met cheaply, it computes exact attention.

**Confidential.** A patent filing is being prepared (`patent/`). Keep this repository private and do
not publish the method (paper, preprint, public talk) before a provisional application is filed.

## Version 1 (December 2026)

| | |
|---|---|
| `aera/` | the library (PyTorch): block summaries, sandwich certificate, optimal selection with exact fallback, decision certificates with global allocation, certificate-aware losses (certificate and block coherence), CertViT model, Morton layout, packed decode index |
| `tests/` | 26 unit tests (`python -m pytest -q tests`) |
| `scripts/` | training (`train.py`, `train_queue.sh`) and benchmarks (`bench_queue.sh` runs the per-model ones; `bench_attention.py`, `bench_decision.py`, `bench_decode.py`, `bench_llm.py`, `probe_llm_bounds.py`), `make_numbers.py` (every number quoted in the report) |
| `notebooks/` | five executed notebooks, built by `notebooks/_build.py` |
| `results/` | every benchmark output as JSON |
| `runs/` | trained checkpoints and training logs |
| `report/` | v1 report (`aera_v1_report.pdf`): what we built and what we saw |
| `patent/` | invention disclosure draft for a patent agent (`aera_invention_disclosure.pdf`) |
| `research/`, `papers/`, `review1/` | Review-I material: literature, theory and proofs, synthetic sanity study, deck |

### Notebooks

1. `01_certificates_on_synthetic_data`: the sandwich bound, block-level soundness and tightness, adaptive cost on clustered / smooth / Gaussian keys, optimality of the selection.
2. `02_training_certvit`: CertViT trained with exact attention (T0), with the certificate as a loss (T1) and with the block-coherence loss (T2), on MNIST and Fashion-MNIST; does each model still use its attention?
3. `03_certified_attention_on_learned_features`: soundness and cost on every attention layer of the trained models; refinement maps.
4. `04_equal_budget_and_decision_certificates`: AERA against top-k dropping and zero-order compensation at equal budget (including prediction flips), and decisions proved identical to the exact model.
5. `05_long_context_decode`: wall-clock decoding over up to 262k cached keys, and a real KV cache (Qwen2.5-0.5B), including an oracle experiment on why it does not certify cheaply.

### Reproduce

```bash
pip install torch torchvision numpy scipy matplotlib pandas jupyter nbconvert pytest transformers
python -m pytest -q tests
bash scripts/train_queue.sh          # all six CertViT runs, 45-85 min each on a shared 4-core CPU, e.g.
# python scripts/train.py --dataset mnist --lam 0 --out runs/mnist_T0
# python scripts/train.py --dataset mnist --lam 1 --reg coherence --out runs/mnist_T2
cd scripts
python bench_attention.py --model mnist_T0 --images 128 --flip_images 1000   # repeat per model
python bench_decision.py  --model mnist_T0 --images 1000 --variants
python bench_decode.py
python bench_llm.py --m 64 && python bench_llm.py --m 16 && python probe_llm_bounds.py
python make_numbers.py
cd .. && python notebooks/_build.py
cd report && latexmk -pdf aera_v1_report.tex && cd ../patent && latexmk -pdf aera_invention_disclosure.tex
```

Data: MNIST and Fashion-MNIST download through torchvision into `$AERA_DATA` (default `/home/user/data`).

## Results in one page

Every number below comes from `results/*.json` through `scripts/make_numbers.py`; the report has the details.

| | |
|---|---|
| Soundness | 0 violations: the error never exceeded the certificate in 314.6 million certified outputs on the six trained models, nor in the synthetic, decoding and language-model tests |
| Training, test accuracy | MNIST: exact T0 98.65 %, certificate loss T1 98.14 %, block-coherence loss T2 98.78 %. Fashion-MNIST: 89.90 %, 88.18 %, 88.71 % (one seed each) |
| Blocks read, final layer, tau_rel = 0.03 | MNIST T0 91.5 %, T2 15.6 % (rank-4 multiply-adds 28.9 % of exact). Fashion T0 84.7 %, T2 32.8 % (46.7 %) |
| Equal budget, 1 of 16 blocks read | MNIST T0: AERA-T median error 0.25 vs 0.49 for top-k dropping, predictions changed 4.6 % vs 12.0 %. Fashion T2: 4.4 % vs 19.7 % |
| Certified decisions | 15 000 test decisions, every one proved equal to the exact model's class. Global allocation read 82.5 % of items on MNIST T0 (87.3 % with a per-query tolerance), 10.2 % on MNIST T2 (12.9 %), 25.0 % on Fashion T2 (28.7 %) |
| Decoding, 262 144 cached keys, 1 CPU thread | 6.41x faster than exact on clustered keys, 1.24x / 4.49x on a smooth sequence (tau_rel 0.01 / 0.05), 0.86x on Gaussian keys (exact fallback) |
| Qwen2.5-0.5B KV cache | no saving: 99.9 % of 64-token blocks read; even a perfect range bound would read 80.8 % (60.3 % with 16-token blocks) |

What did not work:

- T1 (the certificate as a loss) made the final attention uniform on both datasets: entropy 1.0 of its maximum, and replacing attention by a plain average gives the same accuracy. The certificate becomes trivial because attention is switched off. T2's scale-invariant loss avoids this.
- On a real language-model cache, scores spread too much inside each block, and the summary's range bound is about 4.4 times the true range in 64-dimensional heads. This is the main problem for v2.
- Short caches (below about 16k keys) are slower than exact attention in PyTorch, because the fixed cost of a call dominates.
