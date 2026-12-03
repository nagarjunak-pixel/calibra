"""Constant prior-offset decomposition & counterfactual judge bias audit (arXiv:2611.39674).

Separates prompt-independent constant label/option preference (evaluated on content-free or
permuted null counterfactual prompts) from genuine input-conditional signal across binary and
multi-class LLM judges and decision routers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class OffsetBiasAuditReport:
    """Counterfactual prior-offset audit across ``N`` evaluation items and ``C`` classes."""

    n_items: int
    n_classes: int
    mean_null_prior: tuple[float, ...]
    constant_prior_offset: tuple[float, ...]
    max_abs_prior_offset: float
    raw_accuracy: float | None
    debiased_accuracy: float | None
    prior_bias_hazard: bool


def _normalize_prob_matrix(arr: ArrayLike, name: str) -> NDArray[np.float64]:
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 2:
        raise ValueError(f"{name} must have shape (N >= 1, C >= 2)")
    if not np.all(np.isfinite(mat)) or np.any(mat < 0.0):
        raise ValueError(f"{name} must contain finite non-negative probabilities")
    row_sums = mat.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError(f"{name} rows must have positive probability mass")
    return np.asarray(mat / row_sums, dtype=np.float64)


def debias_probabilities_with_null_prior(
    observed_probs: ArrayLike,
    null_counterfactual_probs: ArrayLike,
) -> NDArray[np.float64]:
    """Remove prompt-independent constant prior bias via log-odds null subtraction."""
    obs = _normalize_prob_matrix(observed_probs, "observed_probs")
    nul = _normalize_prob_matrix(null_counterfactual_probs, "null_counterfactual_probs")
    if nul.shape[1] != obs.shape[1]:
        raise ValueError("observed_probs and null_counterfactual_probs must share class count C")

    mean_null = np.clip(nul.mean(axis=0, keepdims=True), _EPS, 1.0)
    mean_null = mean_null / mean_null.sum(axis=1, keepdims=True)

    # Divide by null prior in probability space (equivalent to subtracting log null prior)
    ratio = np.clip(obs, _EPS, 1.0) / mean_null
    return np.asarray(ratio / ratio.sum(axis=1, keepdims=True), dtype=np.float64)


def audit_offset_prior_bias(
    observed_probs: ArrayLike,
    null_counterfactual_probs: ArrayLike,
    labels: Sequence[int] | None = None,
    *,
    max_safe_offset: float = 0.06,
) -> OffsetBiasAuditReport:
    """Audit constant class/position offset inflation vs input-conditional discrimination."""
    if not 0.0 < max_safe_offset < 1.0:
        raise ValueError("max_safe_offset must lie in (0.0, 1.0)")

    obs = _normalize_prob_matrix(observed_probs, "observed_probs")
    nul = _normalize_prob_matrix(null_counterfactual_probs, "null_counterfactual_probs")
    if nul.shape[1] != obs.shape[1]:
        raise ValueError("observed_probs and null_counterfactual_probs must share class count C")

    n_items, n_classes = obs.shape
    uniform = 1.0 / n_classes
    mean_null = nul.mean(axis=0)
    offsets = mean_null - uniform
    max_abs = float(np.max(np.abs(offsets)))

    debiased = debias_probabilities_with_null_prior(obs, nul)

    raw_acc: float | None = None
    deb_acc: float | None = None
    if labels is not None:
        if len(labels) != n_items:
            raise ValueError("labels length must match observed_probs row count N")
        y = np.asarray(labels, dtype=np.int64)
        if np.any((y < 0) | (y >= n_classes)):
            raise ValueError(f"labels must lie in [0, {n_classes - 1}]")
        raw_preds = np.argmax(obs, axis=1)
        deb_preds = np.argmax(debiased, axis=1)
        raw_acc = float(np.mean(raw_preds == y))
        deb_acc = float(np.mean(deb_preds == y))

    return OffsetBiasAuditReport(
        n_items=n_items,
        n_classes=n_classes,
        mean_null_prior=tuple(float(x) for x in mean_null),
        constant_prior_offset=tuple(float(x) for x in offsets),
        max_abs_prior_offset=max_abs,
        raw_accuracy=raw_acc,
        debiased_accuracy=deb_acc,
        prior_bias_hazard=max_abs > max_safe_offset,
    )
