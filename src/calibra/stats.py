"""Frequentist toolkit for comparing models on the same benchmark items.

Everything here is *paired*: two models answered the same questions, so per-item differences,
not two independent accuracies, carry the signal (Dror et al., 2018; Card et al., 2020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt

from calibra.kernels import KernelBridge, get_bridge, stream

F64 = npt.NDArray[np.float64]
_N = NormalDist()


def _z(conf: float) -> float:
    if not 0.0 < conf < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return _N.inv_cdf(0.5 + conf / 2.0)


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def wilson_interval(successes: int, n: int, conf: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion (well-behaved near 0/1 and small n)."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need n > 0 and 0 <= successes <= n")
    z = _z(conf)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The bounds are exactly 0 / 1 at the boundaries; pin them so libm rounding cannot leak in.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high)


def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    """Exact P[X <= k] for X ~ Binomial(n, p), summed in log-space for stability."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    logs = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log1p(-p)
        for i in range(k + 1)
    ]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(v - top) for v in logs))


@dataclass(frozen=True, slots=True)
class McNemarResult:
    only_a_correct: int
    only_b_correct: int
    p_value: float


def mcnemar_exact(correct_a: npt.ArrayLike, correct_b: npt.ArrayLike) -> McNemarResult:
    """Exact (binomial) McNemar test on discordant pairs; two-sided."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2.0 * binom_cdf(min(only_a, only_b), n))
    return McNemarResult(only_a, only_b, p)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    mean_diff: float
    ci: Interval
    p_value: float
    reps: int


def paired_bootstrap(
    scores_a: npt.ArrayLike,
    scores_b: npt.ArrayLike,
    reps: int = 10_000,
    seed: int = 0,
    conf: float = 0.95,
    bridge: KernelBridge | None = None,
) -> BootstrapResult:
    """Percentile bootstrap CI of mean(a - b) over resampled items, plus a two-sided p-value.

    The p-value is the bootstrap-null estimate ``2 * min(P*[d <= 0], P*[d >= 0])`` (clipped to 1),
    the standard ``paired bootstrap`` of Koehn (2004) / Berg-Kirkpatrick et al. (2012).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("paired 1-D arrays of equal, non-zero length required")
    if reps < 1:
        raise ValueError("reps must be >= 1")
    diff = a - b
    means = (bridge or get_bridge()).bootstrap_means(diff, reps, seed)
    alpha = 1.0 - conf
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2.0 * min(float(np.mean(means <= 0)), float(np.mean(means >= 0))))
    est = float(diff.mean())
    return BootstrapResult(est, Interval(est, float(low), float(high)), p, reps)


def sign_flip_permutation(diff: npt.ArrayLike, reps: int = 10_000, seed: int = 0) -> float:
    """Two-sided paired permutation (sign-flip) test of mean(diff) == 0, with +1 smoothing."""
    d = np.asarray(diff, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("diff must be a non-empty 1-D array")
    observed = abs(d.mean())
    hits = 0
    chunk = max(1, 2_000_000 // d.size)
    for r0 in range(0, reps, chunk):
        r1 = min(reps, r0 + chunk)
        bits = stream(seed, r0 * d.size, (r1 - r0) * d.size) & np.uint64(1)
        signs = bits.astype(np.float64).reshape(r1 - r0, d.size) * 2.0 - 1.0
        hits += int(np.sum(np.abs((signs * d).mean(axis=1)) >= observed - 1e-15))
    return (hits + 1) / (reps + 1)


def benjamini_hochberg(p_values: npt.ArrayLike, q: float = 0.05) -> tuple[npt.NDArray[np.bool_], F64]:
    """BH step-up FDR control. Returns (rejected mask, adjusted p-values) in input order."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be a 1-D array in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted <= q, adjusted


def mcnemar_sample_size(p_discordant: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed to detect an accuracy difference ``delta`` with a paired McNemar test.

    Connor (1987) normal approximation; ``p_discordant`` is P(models disagree on an item).
    """
    if not 0 < abs(delta) < p_discordant <= 1:
        raise ValueError("need 0 < |delta| < p_discordant <= 1")
    za = _z(1 - alpha)
    zb = _N.inv_cdf(power)
    n = (za * math.sqrt(p_discordant) + zb * math.sqrt(p_discordant - delta * delta)) ** 2 / (delta * delta)
    return math.ceil(n)
