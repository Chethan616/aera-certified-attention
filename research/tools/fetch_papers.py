"""Download the AERA paper corpus into D:/CAP/papers and build index.csv + refs.bib.

Usage:  python -I fetch_papers.py <ids.json> [<ids2.json> ...]
The ids*.json files hold arXiv metadata (title, authors, date) verified from arxiv.org/abs pages.
"""
import csv, json, os, re, sys, time, urllib.request

ROOT = r"D:\CAP"
PAPERS = os.path.join(ROOT, "papers")
RESEARCH = os.path.join(ROOT, "research")

# id, bibkey, short, category, venue, why-relevant
CORPUS = [
 # (a) foundations
 ("1706.03762","vaswani2017attention","transformer","a_foundations","NeurIPS 2017","Defines scaled dot-product softmax attention: the exact reference AERA certifies against."),
 ("2205.14135","dao2022flashattention","flashattention","a_foundations","NeurIPS 2022","Exact IO-aware attention; the wall-clock baseline any approximate method must beat."),
 ("2307.08691","dao2023flashattention2","flashattention2","a_foundations","ICLR 2024","Better parallel work partitioning for exact attention."),
 ("2407.08608","shah2024flashattention3","flashattention3","a_foundations","NeurIPS 2024","Hopper-specific exact attention; sets the bar for kernel-level speed."),
 ("2009.14794","choromanski2021performer","performer","a_foundations","ICLR 2021","Random-feature kernel linear attention; unbiased but no per-query certificate."),
 ("2006.04768","wang2020linformer","linformer","a_foundations","arXiv 2020","Low-rank projection of keys/values; fixed approximation."),
 ("2102.03902","xiong2021nystromformer","nystromformer","a_foundations","AAAI 2021","Nystrom landmark approximation of the softmax matrix."),
 ("2001.04451","kitaev2020reformer","reformer","a_foundations","ICLR 2020","LSH bucketing of queries/keys."),
 ("2110.15343","chen2021scatterbrain","scatterbrain","a_foundations","NeurIPS 2021","Sparse + low-rank decomposition; closest classical ancestor of 'exact near + summarised far'."),
 ("2007.04825","vyas2020clustered","clustered_attention","a_foundations","NeurIPS 2020","Clustered attention: cluster-centroid summaries with error analysis; prior art for block-mean summaries."),
 ("2003.05997","roy2021routing","routing_transformer","a_foundations","TACL 2021","k-means content routing for sparse attention."),
 ("2305.16300","mohtashami2023landmark","landmark_attention","a_foundations","NeurIPS 2023","Block landmark tokens used to retrieve blocks; learned block representatives."),
 # (b) dynamic sparse / routing
 ("2502.11089","yuan2025nsa","native_sparse_attention","b_dynamic_sparse","ACL 2025","Trainable compressed + selected + sliding branches; block compression tokens."),
 ("2502.13189","lu2025moba","moba","b_dynamic_sparse","arXiv 2025","Mixture of block attention: gate on block mean-pooled keys, top-k blocks."),
 ("2406.10774","tang2024quest","quest","b_dynamic_sparse","ICML 2024","Per-page min/max key bounds give an upper bound on q.k used to pick pages; drops the rest."),
 ("2502.18137","zhang2025sparge","spargeattn","b_dynamic_sparse","ICML 2025","Training-free block-sparse prediction from compressed (mean) q/k blocks, with self-similarity check."),
 ("2503.16428","xu2025xattention","xattention","b_dynamic_sparse","ICML 2025","Antidiagonal scoring to estimate block importance."),
 ("2407.02490","jiang2024minference","minference","b_dynamic_sparse","NeurIPS 2024","Head-specific dynamic sparse patterns for long prefill."),
 ("2303.08810","zhu2023biformer","biformer","b_dynamic_sparse","CVPR 2023","Bi-level routing attention for vision: region-level routing then token attention."),
 ("2502.02770","lin2025twilight","twilight","b_dynamic_sparse","NeurIPS 2025","Top-p pruning, error bounded by (1-p)||V||; adaptive budget per head."),
 ("2602.05191","ni2026doublep","doublep","b_dynamic_sparse","arXiv 2026","Hierarchical top-p with cluster-level estimation then token budgeting."),
 ("2410.16179","chen2024magicpig","magicpig","b_dynamic_sparse","ICLR 2025","LSH importance sampling: unbiased estimator instead of top-k truncation."),
 # (c) compensated sparse
 ("2602.01077","li2026pisa","pisa","c_compensated","NeurIPS 2026","Exact selected blocks + Taylor-approximated unselected blocks; lower error bound than dropping. Closest prior art."),
 ("2601.22379","wang2026spla","spla","c_compensated","arXiv 2026","Block-sparse + linear-attention residual for unselected blocks; second-order Taylor block selection."),
 ("2603.08982","zhou2026svgear","svg_ear","c_compensated","ECCV 2026","Error-aware routing: refine blocks with largest estimated compensation error per cost; cluster-mean compensation."),
 ("2604.12219","zhang2026ridewave","ride_the_wave","c_compensated","arXiv 2026","Precision-allocated sparse attention for video generation."),
 ("2609.31093","tang2026loglinear","block_sparse_loglinear","c_compensated","arXiv 2026","Hierarchical block sparse attention with log-linear complexity."),
 # (d) hierarchical / multipole
 ("2310.11960","kang2023fma","fast_multipole_attention","d_hierarchical","arXiv 2023/2025","Multilevel near-field exact / far-field coarse attention, 1D and 2D (images)."),
 ("2108.02347","nguyen2021fmmformer","fmmformer","d_hierarchical","NeurIPS 2021","Banded near-field + low-rank far-field decomposition."),
 ("2107.11906","zhu2021htransformer","h_transformer_1d","d_hierarchical","ACL 2021","Hierarchical-matrix attention."),
 ("2509.10406","mitchell2025muse","multipole_semantic_attention","d_hierarchical","arXiv 2025","Semantic clustering + multipole (dipole) expansion around centroids."),
 # (e) provable / certified / theory
 ("2310.05869","han2024hyperattention","hyperattention","e_provable","ICLR 2024","Near-linear attention with spectral-norm guarantee under stable-rank/entry assumptions."),
 ("2302.02451","zandieh2023kdeformer","kdeformer","e_provable","ICML 2023","KDE-based sampling with spectral-norm guarantee."),
 ("2602.10056","schroder2026wildcat","wildcat","e_provable","arXiv 2026","Near-linear attention with near-optimal low-rank error guarantees."),
 ("2510.01643","aliakbarpour2025supportbasis","support_basis","e_provable","arXiv 2025","Split large (exact) and small (polynomial-approximated) entries beyond bounded-entry regime."),
 ("2510.05688","desai2025vattention","vattention","e_provable","ICLR 2026","Verified sparse attention: deterministic top-k + sampling with (eps,delta) probabilistic guarantee."),
 ("2512.07647","tzachristas2025topktv","topk_tv_theory","e_provable","arXiv 2025","Deterministic TV certificates for top-k; needs ordered logits (all scores)."),
 ("2611.00585","ataei2026conic","conic_certification","e_provable","arXiv 2026","Conic certification of attention (verification-side)."),
 ("2610.24991","li2026certifiedsparse","certified_sparse_perturbed_retrieval","e_provable","arXiv 2026","High-probability certified sparse attention via perturbed retrieval."),
 ("2609.37261","haverbeck2026hard","approximating_attention_is_hard","e_provable","arXiv 2026","Hardness / lower bounds for approximating attention: limits on what any certificate can promise."),
 ("2302.13214","alman2023bounded","fast_attention_bounded_entries","e_provable","NeurIPS 2023","Sub-quadratic attention possible iff entries are bounded (SETH lower bound)."),
 ("2006.04710","kim2021lipschitz","lipschitz_self_attention","e_provable","ICML 2021","Dot-product self-attention is not globally Lipschitz; L2 attention is. Needed for multi-layer propagation (T5)."),
 ("2002.06622","shi2020robustness","robustness_verification_transformers","e_provable","ICLR 2020","Bound propagation through attention layers (CROWN-style)."),
 # (f) vision / medical
 ("1807.06521","woo2018cbam","cbam","f_vision_medical","ECCV 2018","Baseline: channel + spatial attention module."),
 ("1910.03151","wang2020eca","eca_net","f_vision_medical","CVPR 2020","Baseline: lightweight 1D-conv channel attention."),
 ("1709.01507","hu2018se","squeeze_excitation","f_vision_medical","CVPR 2018","Channel attention ancestor of ECA/CBAM."),
 ("1905.02244","howard2019mobilenetv3","mobilenetv3","f_vision_medical","ICCV 2019","Encoder backbone for the DFUC pipeline."),
 ("1505.04597","ronneberger2015unet","unet","f_vision_medical","MICCAI 2015","Baseline segmentation architecture."),
 ("1804.03999","oktay2018attentionunet","attention_unet","f_vision_medical","MIDL 2018","Attention gates in U-Net skip connections."),
 ("2401.00722","lan2024braunetpp","brau_net_pp","f_vision_medical","arXiv 2024","U-Net with BiFormer dynamic sparse attention for medical segmentation."),
 ("2205.14756","cai2023efficientvit","efficientvit","f_vision_medical","ICCV 2023","Multi-scale ReLU linear attention for high-resolution dense prediction."),
 ("2312.08874","han2024agent","agent_attention","f_vision_medical","ECCV 2024","Agent tokens: softmax-linear hybrid for vision."),
 ("2103.14030","liu2021swin","swin","f_vision_medical","ICCV 2021","Window attention: fixed local sparsity in vision."),
 ("2105.15203","xie2021segformer","segformer","f_vision_medical","NeurIPS 2021","Efficient self-attention with spatial reduction for segmentation."),
 # (g) DFUC
 ("2304.12001","kendrick2023dfuc2022","dfuc2022_summary","g_dfuc","DFUC 2022 (Springer LNCS)","Challenge summary: data, protocol, leaderboard (winner Dice 0.7287)."),
 ("2204.11618","kendrick2022translating","dfuc2022_dataset","g_dfuc","arXiv 2022","Dataset paper: clinical delineation to segmentation masks."),
 ("2209.07313","liao2022hardnetdfus","hardnet_dfus","g_dfuc","DFUC 2022","Winning method (HarDNet-DFUS)."),
]

EXTRA = [  # non-arXiv open-access copy
 ("yap2024dfuc_media", "https://e-space.mmu.ac.uk/635026/1/1-s2.0-S1361841524000781-main.pdf",
  "2024_yap_dfuc_segmentation_challenge_report.pdf", "g_dfuc", "Medical Image Analysis 2024",
  "Diabetic foot ulcers segmentation challenge report: post-challenge analysis (open-access repository copy)."),
]

def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 20000:
        return "cached"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research-script)"})
    data = urllib.request.urlopen(req, timeout=120).read()
    if not data.startswith(b"%PDF"):
        raise RuntimeError("not a PDF (%d bytes)" % len(data))
    with open(path, "wb") as f:
        f.write(data)
    return "%d KB" % (len(data) // 1024)

def bib_escape(s):
    return s.replace("&", r"\&").replace("%", r"\%").replace("$", r"\$").replace("_", r"\_").replace("#", r"\#")

def main():
    meta = {}
    for p in sys.argv[1:]:
        meta.update(json.load(open(p, encoding="utf-8")))
    os.makedirs(PAPERS, exist_ok=True)
    rows, bib = [], []
    for aid, key, short, cat, venue, why in CORPUS:
        m = meta[aid]
        year = m["date"][:4]
        first = re.sub(r"[^a-z]", "", m["authors"][0].split(",")[0].lower()) if m["authors"] else "anon"
        sub = os.path.join(PAPERS, cat)
        os.makedirs(sub, exist_ok=True)
        fname = f"{year}_{first}_{short}.pdf"
        path = os.path.join(sub, fname)
        try:
            status = fetch(f"https://arxiv.org/pdf/{aid}", path)
        except Exception as e:
            status = f"FAILED {e}"
        print(f"{aid:12s} {status:10s} {cat}/{fname}", flush=True)
        rows.append(dict(arxiv=aid, bibkey=key, title=m["title"], first_author=m["authors"][0] if m["authors"] else "",
                         year=year, venue=venue, category=cat, file=f"{cat}/{fname}", why=why, status=status))
        authors = " and ".join(m["authors"][:12]) + (" and others" if len(m["authors"]) > 12 else "")
        title = m["title"].replace('\\"o', '{\\"o}')
        bib.append(f"@article{{{key},\n  title={{{{{bib_escape(title) if '$' not in title else title}}}}},\n  author={{{authors}}},\n"
                   f"  journal={{{bib_escape(venue)}. arXiv:{aid}}},\n  year={{{year}}},\n  url={{https://arxiv.org/abs/{aid}}}\n}}\n")
        time.sleep(1.0)
    for key, url, fname, cat, venue, why in EXTRA:
        path = os.path.join(PAPERS, cat, fname)
        try:
            status = fetch(url, path)
        except Exception as e:
            status = f"FAILED {e}"
        print(f"{key:12s} {status:10s} {cat}/{fname}", flush=True)
        rows.append(dict(arxiv="", bibkey=key, title="Diabetic foot ulcers segmentation challenge report: Benchmark and analysis",
                         first_author="Yap, Moi Hoon", year="2024", venue=venue, category=cat, file=f"{cat}/{fname}", why=why, status=status))
        bib.append(f"@article{{{key},\n  title={{Diabetic foot ulcers segmentation challenge report: Benchmark and analysis}},\n"
                   f"  author={{Yap, Moi Hoon and Kendrick, Connah and others}},\n  journal={{Medical Image Analysis}},\n  year={{2024}},\n"
                   f"  url={{https://doi.org/10.1016/j.media.2024.103153}}\n}}\n")
    with open(os.path.join(PAPERS, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    os.makedirs(RESEARCH, exist_ok=True)
    with open(os.path.join(RESEARCH, "refs.bib"), "w", encoding="utf-8") as f:
        f.write("\n".join(bib))
    print("done:", sum(1 for r in rows if not r["status"].startswith("FAILED")), "/", len(rows))

if __name__ == "__main__":
    main()
