from __future__ import annotations

import numpy as np
import pytest

from calibra.calibration import (
    brier_decomposition,
    expected_calibration_error,
    fit_temperature,
    nll,
    simulate_overconfident,
    top_label_confidence,
)
from calibra.integrity import (
    MinHasher,
    cohen_kappa,
    detect_contamination,
    fnv1a64,
    jaccard,
    krippendorff_alpha,
    longest_common_ngram,
    position_bias,
    shingles,
)
from calibra.irt import estimate_theta, fit_2pl, predict_accuracy, select_anchors, simulate_responses
from calibra.study import arena_recovery, calibration_study, contamination_study, irt_study, kernel_study

# ------------------------------------------------------------------------------------- IRT


def test_irt_recovers_parameters() -> None:
    y, theta, a, b = simulate_responses(60, 300, seed=1)
    m = fit_2pl(y)
    assert np.corrcoef(m.theta, theta)[0, 1] > 0.95
    assert np.corrcoef(m.b, b)[0, 1] > 0.9
    assert np.corrcoef(np.log(m.a), np.log(a))[0, 1] > 0.3
    assert m.iterations >= 1 and np.isfinite(m.log_posterior)
    assert m.prob().shape == (60, 300)


def test_irt_handles_missing_responses_and_validation() -> None:
    y, theta, _, _ = simulate_responses(40, 200, seed=2)
    holes = np.random.default_rng(0).random(y.shape) < 0.3
    y_missing = np.where(holes, np.nan, y)
    m = fit_2pl(y_missing)
    assert np.corrcoef(m.theta, theta)[0, 1] > 0.9
    with pytest.raises(ValueError):
        fit_2pl(np.zeros((1, 5)))
    with pytest.raises(ValueError):
        fit_2pl(np.full((3, 3), 0.5))
    capped = fit_2pl(y, iters=1)
    assert capped.iterations == 1


def test_anchor_prediction_beats_random_subset() -> None:
    res = irt_study(seed=3, n_train=50, n_test=15, n_items=400, k=25)
    assert res["irt_anchor_mae"] < res["random_subset_mae"]
    assert res["theta_spearman"] > 0.95
    y, _, _, _ = simulate_responses(30, 100, seed=4)
    m = fit_2pl(y)
    anchors = select_anchors(m, 10)
    assert anchors.shape == (10,) and len(set(anchors.tolist())) == 10
    assert estimate_theta(m, anchors, np.ones(10)) > estimate_theta(m, anchors, np.zeros(10))
    assert 0 <= predict_accuracy(m, anchors, y[0, anchors]) <= 1
    with pytest.raises(ValueError):
        select_anchors(m, 0)


# ----------------------------------------------------------------------------- calibration


def test_ece_known_values_and_strategies() -> None:
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.6, 0.6])
    correct = np.array([1, 1, 1, 0, 1, 0])
    # width bins: {0.9: acc .75}, {0.6: acc .5} -> 4/6*.15 + 2/6*.1
    assert expected_calibration_error(conf, correct, 10) == pytest.approx(4 / 6 * 0.15 + 2 / 6 * 0.1)
    assert expected_calibration_error([1.0, 1.0], [1, 1], 5) == 0.0
    assert expected_calibration_error(conf, correct, 2, "mass") >= 0
    for bad in (([0.5], [1, 0]), ([1.5], [1]), ([0.5], [2]), ([], [])):
        with pytest.raises(ValueError):
            expected_calibration_error(*bad)
    with pytest.raises(ValueError):
        expected_calibration_error(conf, correct, 0)
    with pytest.raises(ValueError):
        expected_calibration_error(conf, correct, 5, "quantile")


def test_brier_decomposition_identity_for_pure_bins() -> None:
    conf = np.array([0.1] * 10 + [0.7] * 10)
    correct = np.array([0] * 9 + [1] + [1] * 7 + [0] * 3)
    bd = brier_decomposition(conf, correct)
    assert bd.brier == pytest.approx(bd.reliability - bd.resolution + bd.uncertainty)
    assert bd.reliability == pytest.approx(0.0)


def test_temperature_scaling_recovers_true_temperature() -> None:
    logits, labels = simulate_overconfident(n=3000, true_temperature=2.0, seed=5)
    t = fit_temperature(logits, labels)
    assert 1.7 < t < 2.3
    assert nll(logits, labels, t) < nll(logits, labels, 1.0)
    conf, corr = top_label_confidence(logits, labels, t)
    assert conf.shape == corr.shape == (3000,)
    res = calibration_study(seed=1)
    assert res["ece_after"] < res["ece_before"] / 3
    with pytest.raises(ValueError):
        fit_temperature(logits[0], labels)


# ---------------------------------------------------------------------------- contamination


def test_shingles_hashing_and_jaccard() -> None:
    assert fnv1a64(b"") == 0xCBF29CE484222325
    assert fnv1a64(b"a") == 0xAF63DC4C8601EC8C  # published FNV-1a 64 test vector
    assert shingles("") == []
    assert len(shingles("one two")) == 1
    assert jaccard("the quick brown fox", "the quick brown fox") == 1.0
    assert jaccard("", "") == 1.0
    assert jaccard("a b c d", "w x y z") == 0.0
    assert longest_common_ngram("a b c d e", "x b c d y") == 3


def test_minhash_estimates_jaccard() -> None:
    mh = MinHasher(num_perm=256)
    a = " ".join(f"w{i}" for i in range(100))
    b = " ".join(f"w{i}" for i in range(30, 130))
    sig = mh.signatures([a, b])
    est = float(np.mean(sig[0] == sig[1]))
    assert abs(est - jaccard(a, b)) < 0.08
    with pytest.raises(ValueError):
        MinHasher(num_perm=0)


def test_detect_contamination_finds_leaks() -> None:
    bench = ["what is the smallest prime number greater than one hundred and twenty"]
    corpus = [
        "unrelated text about cooking pasta with tomato sauce and basil leaves",
        "Q: what is the smallest prime number greater than one hundred and twenty A: 127",
    ]
    hits = detect_contamination(bench, corpus, threshold=0.5)
    assert [(h.benchmark_index, h.corpus_index) for h in hits] == [(0, 1)]
    assert hits[0].exact_jaccard >= 0.5 and hits[0].longest_shared_ngram >= 10
    with pytest.raises(ValueError):
        detect_contamination(bench, corpus, bands=7)
    res = contamination_study(seed=2, n_bench=60, n_corpus=300, n_leaked=10)
    assert res["precision"] >= 0.9 and res["recall"] >= 0.8


# -------------------------------------------------------------------------------- agreement


def test_cohen_kappa_reference() -> None:
    r1 = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    r2 = ["y"] * 20 + ["y"] * 5 + ["n"] * 10 + ["n"] * 15
    assert cohen_kappa(r1, r2) == pytest.approx(0.4)  # textbook example: po=.7, pe=.5
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def test_krippendorff_alpha_reference() -> None:
    # Krippendorff (2011) reliability data example, nominal alpha = 0.743
    data = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
        [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
    ]
    assert krippendorff_alpha(data, "nominal") == pytest.approx(0.743, abs=1e-3)
    assert krippendorff_alpha(data, "interval") == pytest.approx(0.849, abs=1e-3)
    assert krippendorff_alpha([[1, 1], [1, 1]]) == 1.0
    with pytest.raises(ValueError):
        krippendorff_alpha(data, "ratio")
    with pytest.raises(ValueError):
        krippendorff_alpha([[1, None], [None, 2]])


def test_position_bias() -> None:
    ab = ["A"] * 30 + ["B"] * 10 + ["A"] * 5 + ["tie"] * 5
    ba = ["B"] * 30 + ["B"] * 10 + ["A"] * 5 + ["tie"] * 5
    pb = position_bias(ab, ba)
    assert pb.first_position_wins == 30 and pb.second_position_wins == 0
    assert pb.consistent_rate == pytest.approx(20 / 50) and pb.p_value < 1e-6
    swapped = position_bias(["B"], ["A"])
    assert swapped.second_position_wins == 1
    assert position_bias(["tie"], ["tie"]).p_value == 1.0
    with pytest.raises(ValueError):
        position_bias([], [])


# --------------------------------------------------------------------------- study helpers


def test_study_helpers() -> None:
    ar = arena_recovery(seed=1)
    assert ar["spearman"] > 0.95 and ar["mean_ci_width"] > 0
    ks = kernel_study()
    assert all(k["bit_exact"] for k in ks) and all(k["speedup"] > 0 for k in ks)
