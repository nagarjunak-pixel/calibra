"""Vernier benchmark rank-resolution audit and task-pool sensitivity analysis.

Implements rank confidence intervals, minimum resolvable rank steps, and leave-subset-out
leaderboard reversal counts inspired by Vernier (arXiv:2611.31619).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelRankEntry:
    """Empirical rank and bootstrap confidence interval for a single evaluated model."""

    model: str
    nominal_rank: int
    mean_task_rank: float
    rank_ci_low: float
    rank_ci_high: float


@dataclass(frozen=True)
class VernierResolutionReport:
    """Leaderboard resolution diagnostic quantifying whether rank gaps exceed sampling noise."""

    n_models: int
    n_tasks: int
    minimum_resolvable_rank_step: float
    median_neighbor_rank_gap: float
    over_resolved: bool
    unresolved_adjacent_pairs: tuple[tuple[str, str], ...]
    pool_reversal_pairs: tuple[tuple[str, str], ...]
    entries: tuple[ModelRankEntry, ...]


def _task_ranks_higher_is_better(scores: np.ndarray) -> np.ndarray:
    """Convert an (n_models, n_tasks) score matrix into 1-indexed midranks per task column."""
    n_models, n_tasks = scores.shape
    ranks = np.empty((n_models, n_tasks), dtype=np.float64)
    for t in range(n_tasks):
        col = scores[:, t]
        order = np.argsort(-col, kind="mergesort")
        sorted_vals = col[order]
        i = 0
        while i < n_models:
            j = i + 1
            while j < n_models and sorted_vals[j] == sorted_vals[i]:
                j += 1
            midrank = 0.5 * ((i + 1) + j)
            ranks[order[i:j], t] = midrank
            i = j
    return ranks


def vernier_rank_audit(
    score_matrix: Sequence[Sequence[float]] | np.ndarray,
    model_names: Sequence[str],
    *,
    bootstrap_reps: int = 500,
    confidence: float = 0.95,
    n_pool_splits: int = 5,
    top_k_focus: int = 10,
    seed: int = 0,
) -> VernierResolutionReport:
    """Audit whether a multi-task benchmark resolves the leaderboard ranks it displays.

    Parameters
    ----------
    score_matrix:
        Shape ``(n_models, n_tasks)`` where larger values denote stronger task performance.
    model_names:
        Unique display names corresponding to rows of ``score_matrix``.
    """
    arr = np.asarray(score_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("score_matrix must be 2-dimensional (n_models, n_tasks)")
    n_models, n_tasks = arr.shape
    if n_models < 2 or n_tasks < 2:
        raise ValueError("score_matrix requires at least 2 models and 2 tasks")
    if len(model_names) != n_models or len(set(model_names)) != n_models:
        raise ValueError("model_names must match n_models and contain unique names")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly in (0, 1)")
    if bootstrap_reps < 20:
        raise ValueError("bootstrap_reps must be >= 20")

    task_ranks = _task_ranks_higher_is_better(arr)
    mean_ranks = task_ranks.mean(axis=1)
    order = np.argsort(mean_ranks, kind="mergesort")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tasks, size=(bootstrap_reps, n_tasks))
    boot_mean_ranks = task_ranks[:, idx].mean(axis=2)  # (n_models, bootstrap_reps)
    boot_overall_ranks = np.empty_like(boot_mean_ranks)
    for b in range(bootstrap_reps):
        b_order = np.argsort(boot_mean_ranks[:, b], kind="mergesort")
        boot_overall_ranks[b_order, b] = np.arange(1, n_models + 1, dtype=np.float64)

    alpha = 0.5 * (1.0 - confidence)
    low_q = np.quantile(boot_overall_ranks, alpha, axis=1)
    high_q = np.quantile(boot_overall_ranks, 1.0 - alpha, axis=1)

    half_widths = 0.5 * (high_q - low_q)
    min_resolvable_step = float(np.median(half_widths) * math.sqrt(2.0)) if n_models >= 2 else 0.0

    sorted_mean_ranks = mean_ranks[order]
    neighbor_gaps = np.diff(sorted_mean_ranks)
    median_gap = float(np.median(neighbor_gaps))

    unresolved: list[tuple[str, str]] = []
    for pos in range(n_models - 1):
        i_a = int(order[pos])
        i_b = int(order[pos + 1])
        diffs = boot_mean_ranks[i_b] - boot_mean_ranks[i_a]
        ci_lo = float(np.quantile(diffs, alpha))
        ci_hi = float(np.quantile(diffs, 1.0 - alpha))
        if ci_lo <= 0.0 <= ci_hi:
            unresolved.append((model_names[i_a], model_names[i_b]))

    focus_count = min(n_models, max(2, top_k_focus))
    top_indices = [int(x) for x in order[:focus_count]]
    effective_splits = max(2, min(n_pool_splits, n_tasks))
    fold_indices = np.array_split(np.arange(n_tasks), effective_splits)
    reversals: set[tuple[str, str]] = set()

    for fold in fold_indices:
        keep_mask = np.ones(n_tasks, dtype=bool)
        keep_mask[fold] = False
        if not np.any(keep_mask):
            continue
        sub_means = task_ranks[:, keep_mask].mean(axis=1)
        for pos_a in range(len(top_indices)):
            for pos_b in range(pos_a + 1, len(top_indices)):
                ia = top_indices[pos_a]
                ib = top_indices[pos_b]
                if sub_means[ia] > sub_means[ib]:
                    reversals.add((model_names[ia], model_names[ib]))

    entries = tuple(
        ModelRankEntry(
            model=model_names[int(idx_m)],
            nominal_rank=rank_pos + 1,
            mean_task_rank=float(mean_ranks[int(idx_m)]),
            rank_ci_low=float(low_q[int(idx_m)]),
            rank_ci_high=float(high_q[int(idx_m)]),
        )
        for rank_pos, idx_m in enumerate(order)
    )

    return VernierResolutionReport(
        n_models=n_models,
        n_tasks=n_tasks,
        minimum_resolvable_rank_step=min_resolvable_step,
        median_neighbor_rank_gap=median_gap,
        over_resolved=min_resolvable_step > median_gap,
        unresolved_adjacent_pairs=tuple(unresolved),
        pool_reversal_pairs=tuple(sorted(reversals)),
        entries=entries,
    )
