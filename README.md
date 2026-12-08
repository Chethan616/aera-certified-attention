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
| `scripts/` | training (`train.py`, `train_queue.sh`) and benchmarks (`bench_attention.py`, `bench_decision.py`, `bench_decode.py`, `bench_llm.py`, `probe_llm_bounds.py`), `make_numbers.py` (every number quoted in the report) |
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
bash scripts/train_queue.sh          # all CertViT runs, 35-70 min each on 4 CPU cores, e.g.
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

%%RESULTS%%
