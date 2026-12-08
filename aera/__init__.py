"""AERA v1: Adaptive Error-certified Refinement Attention."""
from .summaries import BlockSummaries, build_summaries
from .certify import coarse_pass, combine, exact_block_sums, phi, range_bounds, select_by_tolerance, select_top
from .attention import (AERAResult, DecodeIndex, aera_attention, aera_cost_ratio, coarse_macs_per_block,
                        exact_attention, exact_decode, topk_block_attention, zero_order_attention)
from .layout import morton_permutation, inverse_permutation, block_map, token_map

__version__ = '1.0.0'
