"""Information-Partitioned Financial Judge Contamination & AUROC Audit.

Grounded in arXiv:2612.04322: when an LLM judge evaluates whether a financial passage
contains sufficient context to determine a numerical answer, exposing the reference
answer inside the judge prompt induces construct contamination (inflating false
determinacy verdicts on under-specified contexts), while prose-only correctness
judges underperform executable-formula verification on arithmetic drift.

This module computes:
1. Answer-exposure flip rate and false-determinacy inflation across paired
   answer-exposed vs answer-masked determinacy verdicts.
2. Exact tie-aware Mann-Whitney / Wilcoxon rank-sum AUROC comparing prose-only
   judge scores against executable-math verification scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class InformationPartitionAuditReport:
    """Summary of answer-exposure contamination and prose-vs-executable AUROC."""

    n_items: int
    answer_exposure_flip_rate: float
    exposed_false_determinacy_rate: float
    masked_false_determinacy_rate: float
    false_determinacy_inflation: float
    prose_auroc: float
    executable_math_auroc: float
    auroc_lift: float
    construct_contamination_hazard: bool


def exact_tie_aware_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Mann-Whitney U / ROC AUC with 0.5 tie weighting."""
    if len(scores) != len(labels) or len(scores) < 2:
        raise ValueError("scores and labels must have equal length >= 2")
    s_arr = np.asarray(scores, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int64)
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("scores must be finite")
    if not np.all((y_arr == 0) | (y_arr == 1)):
        raise ValueError("labels must be binary (0 or 1)")

    pos = s_arr[y_arr == 1]
    neg = s_arr[y_arr == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("labels must contain at least one positive and one negative item")

    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0))
    ties = float(np.sum(diff == 0.0))
    return (wins + 0.5 * ties) / float(pos.size * neg.size)


def audit_information_partition_contamination(
    *,
    ground_truth_determinate: Sequence[int],
    answer_exposed_verdicts: Sequence[int],
    answer_masked_verdicts: Sequence[int],
    calculation_correct: Sequence[int],
    prose_judge_scores: Sequence[float],
    executable_math_scores: Sequence[float],
    max_safe_inflation: float = 0.08,
) -> InformationPartitionAuditReport:
    """Audit construct contamination from answer exposure and prose-vs-math AUROC."""
    n = len(ground_truth_determinate)
    if n < 2:
        raise ValueError("at least 2 evaluation items are required")
    if not (
        len(answer_exposed_verdicts)
        == len(answer_masked_verdicts)
        == len(calculation_correct)
        == len(prose_judge_scores)
        == len(executable_math_scores)
        == n
    ):
        raise ValueError("all per-item sequences must have identical length")
    if not (0.0 < max_safe_inflation < 1.0):
        raise ValueError("max_safe_inflation must lie in (0, 1)")

    gt_det = np.asarray(ground_truth_determinate, dtype=np.int64)
    exp_v = np.asarray(answer_exposed_verdicts, dtype=np.int64)
    msk_v = np.asarray(answer_masked_verdicts, dtype=np.int64)
    for name, arr in (
        ("ground_truth_determinate", gt_det),
        ("answer_exposed_verdicts", exp_v),
        ("answer_masked_verdicts", msk_v),
    ):
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} must contain binary 0/1 entries")

    indet_mask = gt_det == 0
    if not np.any(indet_mask):
        raise ValueError("ground_truth_determinate must include at least one indeterminate (0) item")

    flip_rate = float(np.mean(exp_v != msk_v))
    exp_fdr = float(np.mean(exp_v[indet_mask] == 1))
    msk_fdr = float(np.mean(msk_v[indet_mask] == 1))
    inflation = exp_fdr - msk_fdr

    prose_auc = exact_tie_aware_auroc(prose_judge_scores, calculation_correct)
    math_auc = exact_tie_aware_auroc(executable_math_scores, calculation_correct)
    lift = math_auc - prose_auc

    return InformationPartitionAuditReport(
        n_items=n,
        answer_exposure_flip_rate=round(flip_rate, 6),
        exposed_false_determinacy_rate=round(exp_fdr, 6),
        masked_false_determinacy_rate=round(msk_fdr, 6),
        false_determinacy_inflation=round(inflation, 6),
        prose_auroc=round(prose_auc, 6),
        executable_math_auroc=round(math_auc, 6),
        auroc_lift=round(lift, 6),
        construct_contamination_hazard=inflation > max_safe_inflation,
    )
