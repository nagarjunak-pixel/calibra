"""Statistical validation study: does each method do what it claims, on data with known truth?"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from calibra.arena import bootstrap_leaderboard, bradley_terry, simulate_battles
from calibra.calibration import (
    expected_calibration_error,
    fit_temperature,
    simulate_overconfident,
    top_label_confidence,
)
from calibra.integrity import MinHasher, detect_contamination, shingles
from calibra.irt import fit_2pl, predict_accuracy, select_anchors, simulate_responses
from calibra.kernels import KernelBridge
from calibra.stats import mcnemar_exact, paired_bootstrap, wilson_interval

_VOCAB = [
    "what",
    "which",
    "compute",
    "integer",
    "prime",
    "value",
    "sum",
    "product",
    "matrix",
    "vector",
    "graph",
    "tree",
    "node",
    "edge",
    "path",
    "probability",
    "expected",
    "random",
    "variable",
    "distribution",
    "mean",
    "variance",
    "theorem",
    "prove",
    "lemma",
    "find",
    "smallest",
    "largest",
    "number",
    "given",
    "function",
    "derivative",
    "integral",
    "limit",
    "series",
    "converge",
    "sequence",
    "triangle",
    "circle",
    "angle",
    "area",
    "length",
    "point",
    "line",
    "plane",
    "solve",
    "equation",
    "root",
    "polynomial",
    "degree",
]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def wilson_coverage(trials: int = 2000, n: int = 50, p: float = 0.9, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    k = rng.binomial(n, p, size=trials)
    return float(np.mean([wilson_interval(int(x), n).contains(p) for x in k]))


def _paired_outcomes(
    rng: np.random.Generator, n: int, acc_a: float, acc_b: float, rho: float
) -> tuple[np.ndarray, np.ndarray]:
    """Correlated paired binary outcomes via a shared latent item difficulty."""
    shared = rng.random(n) < rho
    u = rng.random(n)
    a = np.where(shared, u < acc_a, rng.random(n) < acc_a)
    b = np.where(shared, u < acc_b, rng.random(n) < acc_b)
    return a.astype(float), b.astype(float)


def mcnemar_error_rates(trials: int = 1000, n: int = 400, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    null = [mcnemar_exact(*_paired_outcomes(rng, n, 0.7, 0.7, 0.6)).p_value < 0.05 for _ in range(trials)]
    alt = [mcnemar_exact(*_paired_outcomes(rng, n, 0.75, 0.68, 0.6)).p_value < 0.05 for _ in range(trials)]
    return {"type_i_error": float(np.mean(null)), "power_delta_0.07": float(np.mean(alt))}


def bootstrap_coverage(trials: int = 200, n: int = 300, reps: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    truth = 0.75 - 0.70
    hits = 0
    for t in range(trials):
        a, b = _paired_outcomes(rng, n, 0.75, 0.70, 0.6)
        hits += paired_bootstrap(a, b, reps=reps, seed=t).ci.contains(truth)
    return hits / trials


def arena_recovery(seed: int = 0) -> dict[str, float]:
    true = np.array([1150.0, 1100.0, 1060.0, 1000.0, 980.0, 900.0, 850.0, 800.0])
    true = true - true.mean() + 1000.0
    battles = simulate_battles(true, 6000, tie_rate=0.0, seed=seed)
    fit = bradley_terry(battles, true.shape[0], prior_games=0.0)
    lb = bootstrap_leaderboard(battles, true.shape[0], reps=100, seed=seed, prior_games=0.0)
    covered = float(np.mean((lb.low <= true) & (true <= lb.high)))
    return {
        "spearman": _spearman(fit, true),
        "max_abs_error": float(np.max(np.abs(fit - true))),
        "ci_coverage_of_true_ratings": covered,
        "mean_ci_width": float(np.mean(lb.high - lb.low)),
    }


def irt_study(
    seed: int = 0, n_train: int = 60, n_test: int = 20, n_items: int = 600, k: int = 30
) -> dict[str, float]:
    y, theta, a, b = simulate_responses(n_train + n_test, n_items, seed=seed)
    model = fit_2pl(y[:n_train])
    anchors = select_anchors(model, k)
    rng = np.random.default_rng(seed + 1)
    irt_err, rand_err = [], []
    for i in range(n_train, n_train + n_test):
        full = y[i].mean()
        irt_err.append(abs(predict_accuracy(model, anchors, y[i, anchors]) - full))
        rand = rng.choice(n_items, k, replace=False)
        rand_err.append(abs(y[i, rand].mean() - full))
    return {
        "theta_spearman": _spearman(model.theta, theta[:n_train]),
        "difficulty_spearman": _spearman(model.b, b),
        "anchors": float(k),
        "items": float(n_items),
        "irt_anchor_mae": float(np.mean(irt_err)),
        "random_subset_mae": float(np.mean(rand_err)),
    }


def calibration_study(seed: int = 0) -> dict[str, float]:
    logits, labels = simulate_overconfident(true_temperature=2.5, seed=seed)
    t = fit_temperature(logits, labels)
    before = expected_calibration_error(*top_label_confidence(logits, labels))
    after = expected_calibration_error(*top_label_confidence(logits, labels, t))
    return {"true_temperature": 2.5, "fitted_temperature": t, "ece_before": before, "ece_after": after}


def _sentence(rng: np.random.Generator, length: int) -> str:
    return " ".join(rng.choice(_VOCAB, size=length))


def contamination_study(
    seed: int = 0, n_bench: int = 200, n_corpus: int = 2000, n_leaked: int = 40
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    bench = [_sentence(rng, 25) for _ in range(n_bench)]
    corpus = [_sentence(rng, 40) for _ in range(n_corpus)]
    leaked = rng.choice(n_bench, n_leaked, replace=False)
    slots = rng.choice(n_corpus, n_leaked, replace=False)
    for bi, ci in zip(leaked, slots, strict=True):
        w = bench[int(bi)].split()
        for pos in rng.choice(len(w), 2, replace=False):  # light paraphrase: 2 of 25 words replaced
            w[int(pos)] = str(rng.choice(_VOCAB))
        corpus[int(ci)] = "Q: " + " ".join(w) + " A: see solution"
    hits = detect_contamination(bench, corpus, threshold=0.5)
    found = {(h.benchmark_index, h.corpus_index) for h in hits}
    truth = {(int(b), int(c)) for b, c in zip(leaked, slots, strict=True)}
    tp = len(found & truth)
    return {
        "injected": float(n_leaked),
        "flagged": float(len(found)),
        "precision": tp / len(found) if found else 1.0,
        "recall": tp / len(truth),
    }


def kernel_study() -> list[dict[str, Any]]:
    native, numpy_b = KernelBridge(), KernelBridge(use_native=False)
    rng = np.random.default_rng(0)
    diff = rng.choice([-1.0, 0.0, 1.0], size=2000) + rng.normal(scale=0.01, size=2000)
    out: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    a = native.bootstrap_means(diff, 10_000, 7)
    t1 = time.perf_counter()
    b = numpy_b.bootstrap_means(diff, 10_000, 7)
    t2 = time.perf_counter()
    out.append(
        {
            "kernel": "paired bootstrap (n=2000, B=10k)",
            "native_ms": (t1 - t0) * 1e3,
            "numpy_ms": (t2 - t1) * 1e3,
            "bit_exact": bool(np.array_equal(a, b)),
        }
    )
    docs = [_sentence(rng, 60) for _ in range(2000)]
    hasher = MinHasher(128)
    hashed = [shingles(d, hasher.k) for d in docs]
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    np.cumsum([len(h) for h in hashed], out=offsets[1:])
    flat = np.asarray([x for h in hashed for x in h], dtype=np.uint64)
    t0 = time.perf_counter()
    sa = native.minhash(flat, offsets, hasher.seeds)
    t1 = time.perf_counter()
    sb = numpy_b.minhash(flat, offsets, hasher.seeds)
    t2 = time.perf_counter()
    out.append(
        {
            "kernel": "MinHash signatures (2000 docs x 128 perms)",
            "native_ms": (t1 - t0) * 1e3,
            "numpy_ms": (t2 - t1) * 1e3,
            "bit_exact": bool(np.array_equal(sa, sb)),
        }
    )
    for row in out:
        row["speedup"] = row["numpy_ms"] / row["native_ms"]
    return out


def run_study(quick: bool = False) -> dict[str, Any]:
    scale = 4 if quick else 1
    return {
        "wilson_95_coverage": wilson_coverage(trials=2000 // scale),
        "mcnemar": mcnemar_error_rates(trials=1000 // scale),
        "paired_bootstrap_95_coverage": bootstrap_coverage(trials=200 // scale, reps=1000 // scale),
        "arena": arena_recovery(),
        "irt": irt_study(),
        "calibration": calibration_study(),
        "contamination": contamination_study(),
        "kernels": kernel_study(),
        "native_backend": KernelBridge().backend,
    }
