"""Pairwise-preference leaderboards: Bradley-Terry (MM algorithm), bootstrap CIs and online Elo."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from calibra.kernels import stream

F64 = npt.NDArray[np.float64]
Battle = tuple[int, int, float]  # (model_i, model_j, score of i: 1 win, 0.5 tie, 0 loss)
ELO_SCALE = 400.0 / math.log(10.0)


def _validate(battles: Sequence[Battle], n_models: int) -> None:
    if n_models < 2:
        raise ValueError("need at least two models")
    for i, j, s in battles:
        if not (0 <= i < n_models and 0 <= j < n_models) or i == j:
            raise ValueError(f"invalid pair ({i}, {j})")
        if s not in (0.0, 0.5, 1.0):
            raise ValueError("scores must be 0, 0.5 or 1")


def bradley_terry(
    battles: Sequence[Battle],
    n_models: int,
    prior_games: float = 1.0,
    iters: int = 1000,
    tol: float = 1e-10,
) -> F64:
    """Maximum-a-posteriori Bradley-Terry strengths via Hunter's (2004) MM updates.

    Ties count as half a win for each side. ``prior_games`` adds that many virtual games (split
    evenly) between every pair, which guarantees a finite MLE even when a model never loses.
    Returns Elo-scaled ratings (400 / ln 10 per natural-log unit) centred at 1000.
    """
    _validate(battles, n_models)
    wins = np.zeros((n_models, n_models), dtype=np.float64)
    for i, j, s in battles:
        wins[i, j] += s
        wins[j, i] += 1.0 - s
    if prior_games > 0:
        wins += prior_games / 2.0 * (1.0 - np.eye(n_models))
    games = wins + wins.T
    total_wins = wins.sum(axis=1)
    p = np.ones(n_models, dtype=np.float64)
    for _ in range(iters):
        denom = (games / (p[:, None] + p[None, :])).sum(axis=1)
        new = np.where(denom > 0, total_wins / np.where(denom > 0, denom, 1.0), p)
        new = new / np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    out: F64 = 1000.0 + ELO_SCALE * np.log(p)
    return out


def win_probability(rating_i: float, rating_j: float) -> float:
    return float(1.0 / (1.0 + 10.0 ** ((rating_j - rating_i) / 400.0)))


@dataclass(frozen=True, slots=True)
class Leaderboard:
    ratings: F64
    low: F64
    high: F64

    def ranking(self) -> list[int]:
        return [int(i) for i in np.argsort(-self.ratings, kind="stable")]


def bootstrap_leaderboard(
    battles: Sequence[Battle],
    n_models: int,
    reps: int = 200,
    seed: int = 0,
    conf: float = 0.95,
    prior_games: float = 1.0,
) -> Leaderboard:
    """Chatbot-Arena-style percentile CIs: refit Bradley-Terry on battles resampled with replacement."""
    _validate(battles, n_models)
    if not battles:
        raise ValueError("need at least one battle")
    arr = list(battles)
    n = len(arr)
    point = bradley_terry(arr, n_models, prior_games)
    samples = np.empty((reps, n_models), dtype=np.float64)
    for r in range(reps):
        idx = (stream(seed, r * n, n) % np.uint64(n)).astype(np.int64)
        samples[r] = bradley_terry([arr[k] for k in idx], n_models, prior_games, iters=300, tol=1e-8)
    alpha = 1.0 - conf
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2], axis=0)
    return Leaderboard(point, low, high)


def online_elo(battles: Sequence[Battle], n_models: int, k: float = 4.0, initial: float = 1000.0) -> F64:
    """Sequential Elo updates. Unlike Bradley-Terry the result depends on battle order."""
    _validate(battles, n_models)
    r = np.full(n_models, initial, dtype=np.float64)
    for i, j, s in battles:
        e = win_probability(float(r[i]), float(r[j]))
        r[i] += k * (s - e)
        r[j] -= k * (s - e)
    return r


def simulate_battles(true_ratings: F64, n_battles: int, tie_rate: float = 0.1, seed: int = 0) -> list[Battle]:
    """Draw battles from a Bradley-Terry model with a fixed tie probability (for validation)."""
    rng = np.random.default_rng(seed)
    m = true_ratings.shape[0]
    out: list[Battle] = []
    for _ in range(n_battles):
        i, j = rng.choice(m, size=2, replace=False)
        u = rng.random()
        if u < tie_rate:
            out.append((int(i), int(j), 0.5))
        else:
            pw = win_probability(float(true_ratings[i]), float(true_ratings[j]))
            out.append((int(i), int(j), 1.0 if rng.random() < pw else 0.0))
    return out
