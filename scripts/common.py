"""Shared helpers for the benchmark scripts."""
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from aera.data import load  # noqa: E402
from aera.model import CertViT  # noqa: E402

RUNS = os.path.join(ROOT, 'runs')
RESULTS = os.path.join(ROOT, 'results')


def load_model(name: str) -> CertViT:
    model = CertViT()
    model.load_state_dict(torch.load(os.path.join(RUNS, name, 'model.pt'), map_location='cpu'))
    return model.eval()


def dataset_of(name: str) -> str:
    return 'fashion' if name.startswith('fashion') else 'mnist'


@torch.no_grad()
def capture(model: CertViT, x: torch.Tensor):
    """Run the model once; return trunk tokens t and float64 (q, k, v) of every attention layer."""
    mods = model.attn_modules()
    for a in mods:
        a.capture = {}
    t = model.trunk(x)
    q, k, v = model.final_qkv(t)
    model.final_attn.attend(q, k, v)
    layers = [(a.capture['q'].double(), a.capture['k'].double(), a.capture['v'].double()) for a in mods]
    for a in mods:
        a.capture = None
    return t, layers


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort().argsort().double()
    rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-300))


def save(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), 'w') as f:
        json.dump(obj, f, indent=1)
