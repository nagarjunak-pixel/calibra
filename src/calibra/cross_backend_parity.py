"""Cross-backend logit parity and bfloat16 near-tie rank-flip auditor.

Models cross-device (CUDA / Metal / CPU) top-k rank instability caused by low-precision
reduction order and bfloat16 mantissa rounding (arXiv:2611.34462).
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CrossBackendParityReport:
    """Summary of top-1 / top-k rank flips and bfloat16 near-tie sensitivity across prompts."""

    n_queries: int
    top_k: int
    top1_flip_rate: float
    topk_set_mismatch_rate: float
    topk_order_flip_rate: float
    bf16_near_tie_hazard_rate: float
    min_top1_margin: float


def round_to_bf16(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Simulate IEEE-754 round-to-nearest-even conversion to bfloat16 (7-bit significand)."""
    f32 = np.asarray(values, dtype=np.float32)
    raw = f32.view(np.uint32)
    lsb = (raw >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = np.isnan(f32)
    rounded = np.where(is_nan, raw | np.uint32(0x0040_0000), (raw + rounding_bias) & np.uint32(0xFFFF_0000))
    return rounded.view(np.float32).astype(np.float64)


def bf16_ulp_step(x: float) -> float:
    """Return one unit in the last place (ULP) for ``x`` represented in bfloat16."""
    if x == 0.0:
        return float(2.0**-133)
    packed = struct.pack(">f", float(x))
    bits = struct.unpack(">I", packed)[0]
    exp_unbiased = ((bits >> 23) & 0xFF) - 127
    return float(2.0 ** (exp_unbiased - 7))


def audit_cross_backend_parity(
    reference_logits: Sequence[Sequence[float]] | np.ndarray,
    candidate_logits: Sequence[Sequence[float]] | np.ndarray,
    *,
    top_k: int = 5,
    bf16_ulp_multiplier: float = 2.0,
) -> CrossBackendParityReport:
    """Compare candidate backend logits against a float64/float32 reference oracle."""
    ref = np.asarray(reference_logits, dtype=np.float64)
    cand = np.asarray(candidate_logits, dtype=np.float64)
    if ref.ndim != 2 or cand.shape != ref.shape:
        raise ValueError("reference_logits and candidate_logits must share 2D shape (n_queries, vocab)")
    n_queries, vocab = ref.shape
    if n_queries < 1 or vocab < 2:
        raise ValueError("require at least 1 query and vocab >= 2")
    k = min(max(1, top_k), vocab)

    top1_flips = 0
    set_mismatches = 0
    order_flips = 0
    bf16_hazards = 0
    margins: list[float] = []

    for q in range(n_queries):
        r_order = np.argsort(-ref[q], kind="mergesort")[:k]
        c_order = np.argsort(-cand[q], kind="mergesort")[:k]
        if int(r_order[0]) != int(c_order[0]):
            top1_flips += 1
        if set(r_order.tolist()) != set(c_order.tolist()):
            set_mismatches += 1
        if r_order.tolist() != c_order.tolist():
            order_flips += 1

        top1_val = float(ref[q, r_order[0]])
        runner_idx = int(np.argsort(-ref[q], kind="mergesort")[1])
        top2_val = float(ref[q, runner_idx])
        margin = top1_val - top2_val
        margins.append(margin)
        bf16_rounded = round_to_bf16(ref[q, [int(r_order[0]), runner_idx]])
        if bf16_rounded[0] <= bf16_rounded[1] or margin <= bf16_ulp_multiplier * bf16_ulp_step(top1_val):
            bf16_hazards += 1

    return CrossBackendParityReport(
        n_queries=n_queries,
        top_k=k,
        top1_flip_rate=top1_flips / n_queries,
        topk_set_mismatch_rate=set_mismatches / n_queries,
        topk_order_flip_rate=order_flips / n_queries,
        bf16_near_tie_hazard_rate=bf16_hazards / n_queries,
        min_top1_margin=min(margins),
    )
