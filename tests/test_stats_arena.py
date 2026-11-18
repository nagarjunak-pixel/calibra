from __future__ import annotations

import math

import numpy as np
import pytest

from calibra.arena import (
    bootstrap_leaderboard,
    bradley_terry,
    online_elo,
    simulate_battles,
    win_probability,
)
from calibra.kernels import KernelBridge
from calibra.stats import (
    Interval,
    benjamini_hochberg,
    binom_cdf,
    mcnemar_exact,
    mcnemar_sample_size,
    paired_bootstrap,
    sign_flip_permutation,
    wilson_interval,
)
from calibra.study import bootstrap_coverage, mcnemar_error_rates, wilson_coverage

# ------------------------------------------------------------------------------- intervals


def test_wilson_interval_known_values() -> None:
    iv = wilson_interval(8, 10)
    # Reference: Wilson (1927) / R prop.test(correct=FALSE) -> [0.4902, 0.9433]
    assert iv.low == pytest.approx(0.4902, abs=1e-4)
    assert iv.high == pytest.approx(0.9433, abs=1e-4)
    assert wilson_interval(0, 20).low == 0.0 and wilson_interval(20, 20).high == 1.0
    assert Interval(0.5, 0.4, 0.6).contains(0.45)
    for bad in ((5, 0), (-1, 10), (11, 10)):
        with pytest.raises(ValueError):
            wilson_interval(*bad)
    with pytest.raises(ValueError):
        wilson_interval(5, 10, conf=1.5)


def test_binomial_cdf_matches_exact_sum() -> None:
    for n in (1, 7, 30):
        for k in range(-1, n + 2):
            exact = sum(math.comb(n, i) for i in range(0, min(k, n) + 1)) / 2**n if k >= 0 else 0.0
            assert binom_cdf(k, n) == pytest.approx(exact, rel=1e-9, abs=1e-15)
    assert binom_cdf(2, 10, 0.3) == pytest.approx(0.3827827864, rel=1e-9)


# --------------------------------------------------------------------------------- McNemar


def test_mcnemar_exact_reference_values() -> None:
    a = [1] * 10 + [0] * 2 + [1] * 30 + [0] * 8
    b = [0] * 10 + [1] * 2 + [1] * 30 + [0] * 8
    res = mcnemar_exact(a, b)
    assert (res.only_a_correct, res.only_b_correct) == (10, 2)
    assert res.p_value == pytest.approx(2 * sum(math.comb(12, i) for i in range(3)) / 2**12)
    assert mcnemar_exact([1, 0], [1, 0]).p_value == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact([1, 0], [1])


def test_mcnemar_type_i_error_and_power_by_simulation() -> None:
    rates = mcnemar_error_rates(trials=300, n=300, seed=4)
    assert rates["type_i_error"] <= 0.08  # exact test is conservative at alpha = 0.05
    assert rates["power_delta_0.07"] >= 0.6


def test_sample_size_formula() -> None:
    n = mcnemar_sample_size(0.2, 0.05)
    assert 600 < n < 700  # Connor (1987): ~ 625 for pd=0.2, delta=0.05, alpha=.05, power=.8
    assert mcnemar_sample_size(0.2, 0.1) < n
    with pytest.raises(ValueError):
        mcnemar_sample_size(0.05, 0.1)


# ------------------------------------------------------------------------------- bootstrap


def test_paired_bootstrap_basic_and_backends_agree() -> None:
    rng = np.random.default_rng(0)
    a = (rng.random(500) < 0.8).astype(float)
    b = (rng.random(500) < 0.6).astype(float)
    nat = paired_bootstrap(a, b, reps=2000, seed=1, bridge=KernelBridge(use_native=True))
    py = paired_bootstrap(a, b, reps=2000, seed=1, bridge=KernelBridge(use_native=False))
    assert nat == py
    assert nat.ci.low < nat.mean_diff < nat.ci.high
    assert nat.ci.low > 0 and nat.p_value < 0.01
    same = paired_bootstrap(a, a, reps=500)
    assert same.mean_diff == 0.0 and same.p_value == 1.0
    for bad in (([1.0], [1.0, 2.0]), ([], [])):
        with pytest.raises(ValueError):
            paired_bootstrap(*bad)
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [0.0], reps=0)


def test_bootstrap_and_wilson_coverage_by_simulation() -> None:
    assert 0.88 <= bootstrap_coverage(trials=60, n=300, reps=400, seed=2) <= 1.0
    assert 0.92 <= wilson_coverage(trials=1500, n=40, p=0.85, seed=3) <= 0.99


def test_sign_flip_permutation() -> None:
    assert sign_flip_permutation(np.full(30, 0.5), reps=500) < 0.01
    rng = np.random.default_rng(0)
    p = sign_flip_permutation(rng.normal(size=200), reps=2000, seed=3)
    assert p > 0.05
    assert sign_flip_permutation([0.3], reps=10) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        sign_flip_permutation([])


def test_benjamini_hochberg_reference() -> None:
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    rejected, adj = benjamini_hochberg(p, q=0.05)
    assert rejected.tolist() == [True, True, True, True, False]
    assert adj.tolist() == pytest.approx([0.025, 0.05, 0.05, 0.025, 0.5])
    rej2, _ = benjamini_hochberg([0.04, 0.9], q=0.05)
    assert rej2.tolist() == [False, False]
    with pytest.raises(ValueError):
        benjamini_hochberg([1.2])


# ----------------------------------------------------------------------------------- arena


def test_bradley_terry_recovers_ratings() -> None:
    true = np.array([1200.0, 1100.0, 1000.0, 900.0, 800.0])
    battles = simulate_battles(true, 5000, tie_rate=0.1, seed=1)
    fit = bradley_terry(battles, 5, prior_games=0.0)
    assert list(np.argsort(-fit)) == [0, 1, 2, 3, 4]
    assert np.allclose(fit - fit.mean(), true - true.mean(), atol=40)
    assert fit.mean() == pytest.approx(1000.0)


def test_bradley_terry_mm_fixed_point_and_prior() -> None:
    battles = [(0, 1, 1.0)] * 3 + [(0, 1, 0.0)]
    fit = bradley_terry(battles, 2, prior_games=0.0)
    # MLE: p0/p1 = 3 -> Elo gap = 400 log10(3)
    assert fit[0] - fit[1] == pytest.approx(400 * math.log10(3), rel=1e-6)
    unbeaten = bradley_terry([(0, 1, 1.0)] * 5, 2, prior_games=1.0)
    assert np.isfinite(unbeaten).all() and unbeaten[0] > unbeaten[1]
    isolated = bradley_terry([(0, 1, 0.5)], 3, prior_games=0.0)  # model 2 never plays
    assert np.isfinite(isolated).all()
    assert win_probability(1100, 1000) == pytest.approx(1 / (1 + 10 ** (-0.25)))


def test_leaderboard_bootstrap_and_elo() -> None:
    true = np.array([1100.0, 1000.0, 900.0])
    battles = simulate_battles(true, 1500, seed=2)
    lb = bootstrap_leaderboard(battles, 3, reps=40, seed=0)
    assert lb.ranking() == [0, 1, 2]
    assert np.all(lb.low <= lb.ratings) and np.all(lb.ratings <= lb.high)
    elo = online_elo(battles, 3, k=8)
    assert list(np.argsort(-elo)) == [0, 1, 2]
    assert online_elo(list(reversed(battles)), 3, k=8).tolist() != elo.tolist()  # order-dependent
    for bad in ([(0, 0, 1.0)], [(0, 5, 1.0)], [(0, 1, 0.7)]):
        with pytest.raises(ValueError):
            bradley_terry(bad, 3)
    with pytest.raises(ValueError):
        bradley_terry([], 1)
    with pytest.raises(ValueError):
        bootstrap_leaderboard([], 2)
