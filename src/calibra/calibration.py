"""Calibration metrics (ECE, Brier decomposition) and post-hoc temperature scaling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


def _bins(conf: F64, n_bins: int, strategy: str) -> npt.NDArray[np.int64]:
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "width":
        out: npt.NDArray[np.int64] = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
        return out
    if strategy == "mass":
        ranks = np.argsort(np.argsort(conf, kind="stable"), kind="stable")
        out = (ranks * n_bins // conf.shape[0]).astype(np.int64)
        return out
    raise ValueError("strategy must be 'width' or 'mass'")


def _check(conf: npt.ArrayLike, correct: npt.ArrayLike) -> tuple[F64, F64]:
    c = np.asarray(conf, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if c.shape != y.shape or c.ndim != 1 or c.size == 0:
        raise ValueError("confidences and outcomes must be equal-length non-empty 1-D arrays")
    if np.any((c < 0) | (c > 1)) or np.any((y != 0) & (y != 1)):
        raise ValueError("confidences must be in [0, 1] and outcomes in {0, 1}")
    return c, y


def expected_calibration_error(
    confidence: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 15, strategy: str = "width"
) -> float:
    """ECE = sum_b |B_b|/n * |acc(B_b) - conf(B_b)| (Guo et al., 2017); ``mass`` = equal-count bins."""
    c, y = _check(confidence, correct)
    idx = _bins(c, n_bins, strategy)
    total = 0.0
    for b in np.unique(idx):
        sel = idx == b
        total += sel.mean() * abs(y[sel].mean() - c[sel].mean())
    return float(total)


@dataclass(frozen=True, slots=True)
class BrierDecomposition:
    brier: float
    reliability: float
    resolution: float
    uncertainty: float


def brier_decomposition(
    confidence: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = 10
) -> BrierDecomposition:
    """Murphy (1973): Brier ≈ reliability - resolution + uncertainty (exact when bins are pure)."""
    c, y = _check(confidence, correct)
    idx = _bins(c, n_bins, "width")
    base = y.mean()
    rel = res = 0.0
    for b in np.unique(idx):
        sel = idx == b
        w = sel.mean()
        rel += w * (c[sel].mean() - y[sel].mean()) ** 2
        res += w * (y[sel].mean() - base) ** 2
    return BrierDecomposition(float(np.mean((c - y) ** 2)), float(rel), float(res), float(base * (1 - base)))


def _log_softmax(z: F64) -> F64:
    m = z.max(axis=1, keepdims=True)
    out: F64 = z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))
    return out


def nll(logits: npt.ArrayLike, labels: npt.ArrayLike, temperature: float = 1.0) -> float:
    z = np.asarray(logits, dtype=np.float64) / temperature
    y = np.asarray(labels, dtype=np.int64)
    return float(-_log_softmax(z)[np.arange(y.shape[0]), y].mean())


def fit_temperature(
    logits: npt.ArrayLike, labels: npt.ArrayLike, lo: float = 0.05, hi: float = 20.0
) -> float:
    """Temperature scaling (Guo et al., 2017): argmin_T NLL(logits / T) via golden-section on log T.

    NLL(logits / T) is unimodal in log T for fixed logits, so the search is exact to tolerance.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if z.ndim != 2 or y.shape != (z.shape[0],):
        raise ValueError("logits must be (n, classes) and labels (n,)")
    g = (math.sqrt(5) - 1) / 2
    a, b = math.log(lo), math.log(hi)
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(z, y, math.exp(c)), nll(z, y, math.exp(d))
    while b - a > 1e-6:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(z, y, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(z, y, math.exp(d))
    return math.exp((a + b) / 2)


def top_label_confidence(
    logits: npt.ArrayLike, labels: npt.ArrayLike, temperature: float = 1.0
) -> tuple[F64, F64]:
    """(max softmax probability, correctness) pairs for ECE on multi-class predictions."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    probs = np.exp(_log_softmax(z))
    pred = probs.argmax(axis=1)
    return probs.max(axis=1), (pred == np.asarray(labels)).astype(np.float64)


def simulate_overconfident(
    n: int = 4000, classes: int = 4, true_temperature: float = 2.5, seed: int = 0
) -> tuple[F64, npt.NDArray[np.int64]]:
    """Logits whose labels are drawn from softmax(logits / true_temperature): an overconfident model."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=3.0, size=(n, classes))
    probs = np.exp(_log_softmax(logits / true_temperature))
    labels = np.array([rng.choice(classes, p=p) for p in probs], dtype=np.int64)
    return logits, labels
