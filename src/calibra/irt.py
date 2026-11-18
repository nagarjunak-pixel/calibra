"""Two-parameter logistic item response theory and IRT-based efficient benchmarking.

``P(model i answers item j correctly) = sigmoid(a_j * (theta_i - b_j))``. ``theta`` is model
ability, ``b`` item difficulty and ``a > 0`` item discrimination. The fit is a joint MAP estimate
with Gaussian priors, computed by block-coordinate Newton updates: abilities given items, then
items given abilities. Missing responses (NaN) are supported, so models evaluated on
different subsets can share one fit.

``predict_accuracy`` uses a fitted item bank to estimate a new model's full-benchmark accuracy
from a handful of anchor items, in the spirit of tinyBenchmarks (Polo et al., 2024).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]


def _sigmoid(x: F64) -> F64:
    out: F64 = 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))
    return out


@dataclass(frozen=True, slots=True)
class IRTModel:
    theta: F64  # (n_models,)
    a: F64  # (n_items,)
    b: F64  # (n_items,)
    iterations: int
    log_posterior: float

    def prob(self, theta: F64 | None = None) -> F64:
        th = self.theta if theta is None else theta
        out: F64 = _sigmoid(self.a[None, :] * (th[:, None] - self.b[None, :]))
        return out


def _log_post(
    y: F64, mask: npt.NDArray[np.bool_], theta: F64, alpha: F64, b: F64, sa: float, sb: float
) -> float:
    p = _sigmoid(np.exp(alpha)[None, :] * (theta[:, None] - b[None, :]))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    ll = np.where(mask, y * np.log(p) + (1 - y) * np.log1p(-p), 0.0).sum()
    prior = -0.5 * (theta @ theta + (alpha @ alpha) / sa**2 + (b @ b) / sb**2)
    return float(ll + prior)


def _theta_step(y: F64, mask: npt.NDArray[np.bool_], theta: F64, a: F64, b: F64) -> F64:
    p = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    r = np.where(mask, y - p, 0.0)
    w = np.where(mask, p * (1 - p), 0.0)
    grad = (r * a[None, :]).sum(axis=1) - theta
    hess = -(w * (a * a)[None, :]).sum(axis=1) - 1.0
    out: F64 = theta - np.clip(grad / hess, -1.0, 1.0)
    return out


def fit_2pl(
    responses: npt.ArrayLike,
    iters: int = 200,
    tol: float = 1e-6,
    prior_log_a_sd: float = 0.5,
    prior_b_sd: float = 2.0,
) -> IRTModel:
    """Joint MAP 2PL fit on a (models x items) 0/1 matrix; ``NaN`` marks a missing response."""
    y_raw = np.asarray(responses, dtype=np.float64)
    if y_raw.ndim != 2 or min(y_raw.shape) < 2:
        raise ValueError("responses must be a 2-D matrix with >= 2 models and >= 2 items")
    mask = ~np.isnan(y_raw)
    y = np.where(mask, y_raw, 0.0)
    if np.any((y != 0) & (y != 1)):
        raise ValueError("responses must be 0, 1 or NaN")
    n_models, n_items = y.shape
    acc = np.where(mask, y, 0).sum(axis=0) / np.maximum(mask.sum(axis=0), 1)
    b = -np.log(np.clip(acc, 0.02, 0.98) / (1 - np.clip(acc, 0.02, 0.98)))
    alpha = np.zeros(n_items)
    row_acc = np.where(mask, y, 0).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
    theta = np.log(np.clip(row_acc, 0.02, 0.98) / (1 - np.clip(row_acc, 0.02, 0.98)))
    sa2, sb2 = prior_log_a_sd**2, prior_b_sd**2
    prev = -np.inf
    done = 0
    for step in range(1, iters + 1):
        done = step
        theta = _theta_step(y, mask, theta, np.exp(alpha), b)
        a = np.exp(alpha)
        p = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
        r = np.where(mask, y - p, 0.0)
        w = np.where(mask, p * (1 - p), 0.0)
        diff = theta[:, None] - b[None, :]
        g_b = -a * r.sum(axis=0) - b / sb2
        h_b = -(a * a) * w.sum(axis=0) - 1.0 / sb2
        g_al = a * (r * diff).sum(axis=0) - alpha / sa2
        h_al = -(a * a) * (w * diff * diff).sum(axis=0) - 1.0 / sa2
        b = b - np.clip(g_b / h_b, -1.0, 1.0)
        alpha = alpha - np.clip(g_al / h_al, -0.5, 0.5)
        lp = _log_post(y, mask, theta, alpha, b, prior_log_a_sd, prior_b_sd)
        if abs(lp - prev) < tol * max(1.0, abs(lp)):
            prev = lp
            break
        prev = lp
    return IRTModel(theta=theta, a=np.exp(alpha), b=b, iterations=done, log_posterior=float(prev))


def estimate_theta(model: IRTModel, items: I64, responses: npt.ArrayLike, steps: int = 50) -> float:
    """MAP ability of a new model from its responses on ``items`` (standard-normal prior)."""
    y = np.asarray(responses, dtype=np.float64)[None, :]
    mask = np.ones_like(y, dtype=bool)
    theta = np.zeros(1)
    for _ in range(steps):
        theta = _theta_step(y, mask, theta, model.a[items], model.b[items])
    return float(theta[0])


def select_anchors(model: IRTModel, k: int) -> I64:
    """Pick ``k`` items spanning the difficulty range, choosing the most discriminative per stratum."""
    n = model.b.shape[0]
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n_items")
    order = np.argsort(model.b, kind="stable")
    strata = np.array_split(order, k)
    out = [int(s[np.argmax(model.a[s])]) for s in strata]
    return np.asarray(sorted(out), dtype=np.int64)


def predict_accuracy(model: IRTModel, items: I64, responses: npt.ArrayLike) -> float:
    """Expected full-benchmark accuracy given responses on the anchor ``items`` only."""
    theta = estimate_theta(model, items, responses)
    return float(model.prob(np.array([theta])).mean())


def simulate_responses(n_models: int, n_items: int, seed: int = 0) -> tuple[F64, F64, F64, F64]:
    """Draw (responses, theta, a, b) from a ground-truth 2PL model for validation."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=n_models)
    a = np.exp(rng.normal(scale=0.35, size=n_items))
    b = rng.normal(scale=1.2, size=n_items)
    p = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    y = (rng.random(p.shape) < p).astype(np.float64)
    return y, theta, a, b
