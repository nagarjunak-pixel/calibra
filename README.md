# Calibra: Statistically Rigorous LLM Evaluation

[![Calibra CI](https://github.com/nagarjunak-pixel/calibra/actions/workflows/ci.yml/badge.svg)](https://github.com/nagarjunak-pixel/calibra/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue) ![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C) ![mypy strict](https://img.shields.io/badge/mypy-strict-success) ![coverage](https://img.shields.io/badge/coverage-%E2%89%A595%25-brightgreen) ![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)

**"Model B scored 71.3% vs 70.1%" says nothing until you know whether the gap is real, whether the leaderboard ranks are stable, whether the confidences mean anything, and whether the test set leaked into training data.**
Calibra answers those four questions with established methods, and every method is checked against synthetic data where the true answer is known.

| Question | Methods |
| --- | --- |
| Is the improvement real? | Paired bootstrap CI and p-value, exact McNemar test, sign-flip permutation test, Wilson intervals, Benjamini–Hochberg FDR control, McNemar sample-size and power calculation |
| Is the leaderboard stable? | Bradley–Terry ratings via Hunter's MM algorithm (ties, prior games), Chatbot-Arena-style bootstrap CIs, and order-dependent online Elo for contrast |
| Can we evaluate on fewer items? | 2PL item response theory (joint MAP, missing data allowed), stratified anchor selection, and accuracy prediction from anchors (tinyBenchmarks-style) |
| Are the confidences meaningful? | ECE (equal-width and equal-mass bins), Murphy Brier decomposition, temperature scaling |
| Did the test set leak? | MinHash + LSH banding with exact-Jaccard verification, and longest shared n-gram |
| Can we trust the LLM judge? | Cohen's κ, Krippendorff's α (nominal and interval, missing data allowed), position-bias swap test with exact sign test, and **story-blind 7-check receipt verification** (`receipt_atomic_judge.py`) |
| Does an agent survive multi-trial deployment? | Exact unbiased combinatorial **`pass@k` vs `pass^k`** reliability (`compute_multi_trial_reliability`), **`Vernier` rank-resolution & pool-reversal diagnostics** (`vernier_resolution.py`, `arXiv:2611.31619`), and **`bfloat16` cross-backend top-`k` parity auditing** (`cross_backend_parity.py`, `arXiv:2611.34462`) |

The hot loops (bootstrap resampling, MinHash) run in **native C++20 kernels that are bit-exact with their NumPy twins**. Both backends use the same counter-based SplitMix64 stream and sum sequentially, and the C++ build sets `-ffp-contract=off`.

## Validation study: does each method do what it claims?

`uv run calibra study` generates data from known ground-truth models and checks each method's output against that truth. CI re-runs it on every push, and the raw output is in [`benchmarks/study.json`](benchmarks/study.json).

| Method | Check (ground truth known) | Result |
| --- | --- | --- |
| Wilson 95% interval | coverage at n=50, p=0.9 (2,000 trials) | **0.968** |
| Exact McNemar | type-I error at α=0.05 / power at Δ=0.07, n=400 | **0.042 / 0.851** |
| Paired bootstrap 95% CI | coverage of the true accuracy gap (200 trials) | **0.945** |
| Bradley–Terry (8 models, 6k battles) | Spearman ρ vs true ratings / max \|error\| | **1.000 / 23 Elo** |
| Arena bootstrap CIs | share of true ratings inside their CI / mean width | **7 of 8 / 31.8 Elo** |
| 2PL IRT | Spearman ρ of ability θ / difficulty b | **0.991 / 0.959** |
| IRT anchors (30 of 600 items, 5%) | full-benchmark accuracy MAE vs a random 30-item subset | **0.042 vs 0.068 (38% lower)** |
| Temperature scaling | fitted T (true 2.5) / ECE before → after | **2.41 / 0.202 → 0.019** |
| MinHash-LSH contamination | precision / recall on 40 lightly paraphrased leaks | **1.000 / 0.975** |

| Native kernel (clang++ -O3) | native | NumPy twin | speedup | bit-exact |
| --- | --- | --- | --- | --- |
| Paired bootstrap, n=2,000, B=10,000 | 11.6 ms | 115.8 ms | 10.0× | ✅ |
| MinHash signatures, 2,000 docs × 128 perms | 13.1 ms | 40.9 ms | 3.1× | ✅ |

The study also shows the methods' limits. Wilson is slightly conservative near p=0.9, the exact McNemar test is conservative (0.042 < 0.05), and one arena CI out of eight misses at a nominal 95%. The numbers are reported as measured.

## Architecture

```mermaid
flowchart LR
    R["Per-item results / judge verdicts / battles / logits / corpora"] --> S["stats.py: paired bootstrap · McNemar · permutation · Wilson · BH · power"]
    R --> A["arena.py: Bradley-Terry MM · bootstrap CIs · Elo"]
    R --> I["irt.py: 2PL joint MAP · anchors · accuracy prediction"]
    R --> C["calibration.py: ECE · Brier decomposition · temperature scaling"]
    R --> G["integrity.py: MinHash-LSH contamination · κ · α · position bias"]
    S --> K["C++20 kernels: SplitMix64 bootstrap · MinHash"]
    G --> K
    K --- T["NumPy twins (bit-exact)"]
    S --> API["FastAPI /v1/compare /arena /calibration /contamination /agreement /fdr /offset-audit"]
    A --> API
    C --> API
    G --> API
    I --> ST["study.py: known-truth validation"]
```

## Quick start

```bash
uv sync --python 3.13 --all-extras
uv run calibra study                         # validation study (~5 s)
uv run calibra compare model_a.txt model_b.txt   # one per-item score per line, same item order
uv run calibra serve --port 8097             # http://127.0.0.1:8097/docs
```

```python
from calibra import paired_bootstrap, mcnemar_exact, bootstrap_leaderboard, fit_2pl, select_anchors, predict_accuracy

res = paired_bootstrap(correct_a, correct_b, reps=10_000, seed=0)
print(res.mean_diff, res.ci.low, res.ci.high, res.p_value)
print(mcnemar_exact(correct_a, correct_b).p_value)

board = bootstrap_leaderboard(battles, n_models=8, reps=200)   # battles: (i, j, 1 | 0.5 | 0)
irt = fit_2pl(response_matrix)                                  # models x items, NaN = missing
anchors = select_anchors(irt, k=30)
estimate = predict_accuracy(irt, anchors, new_model_responses[anchors])
```

## Engineering guarantees

- **Reference values from the literature are pinned in tests:**
  - Krippendorff's α = 0.743 nominal and 0.849 interval on his 2011 reliability dataset.
  - Wilson [0.4902, 0.9433] for 8/10.
  - Cohen's κ = 0.4 on the textbook table.
  - The FNV-1a 64-bit test vectors.
  - Benjamini–Hochberg adjusted p-values.
  - Exact binomial CDFs checked against `math.comb`.
  - The Bradley–Terry MLE checked against its closed form (Elo gap = 400·log₁₀ 3 for a 3:1 record).
- **Bit-exact native ↔ NumPy kernels**, checked with Hypothesis property tests over random lengths, seeds and values.
- **Gates:** ruff, `mypy --strict` on src and tests, pytest with **≥95% branch coverage** (currently 99%+), C++ built with `-Wall -Wextra -Werror` in CI. **No mocks.**
- **`v1.3.0` — Information-Partitioned Financial Judge Audit (`src/calibra/information_partition_judge.py`, `POST /v1/finqa-partition`, `arXiv:2612.04322`):** Quantifies construct contamination when reference answers leak into context-determinacy judge prompts (`false_determinacy_inflation`) and measures exact tie-aware Mann-Whitney AUROC lift from prose-only judges to executable-formula verifiers.
- **`v1.2.0` — `OffsetSplit` Prior-Bias Decomposition (`src/calibra/offset_bias_audit.py`, `POST /v1/offset-audit`, `arXiv:2611.39674`):** Separates prompt-independent constant label/option preference (measured on content-free or permuted null counterfactuals) from genuine input-conditional discrimination across binary and multi-class LLM judges and decision routers.

## Scope and honest limits

- IRT is a joint MAP estimate, not marginal maximum likelihood with EM. That is accurate for ranking and prediction, but discrimination parameters are recovered less precisely than abilities and difficulties.
- The bootstrap p-value is the percentile approximation, which fits typical eval sample sizes. For very small n, use the exact McNemar test or the permutation test.
- Contamination detection finds near-duplicates at the shingle level. It does not detect semantic paraphrases that share no surface n-grams.

## References

Koehn (2004) · Berg-Kirkpatrick et al. (2012) · Dror et al. (2018) · Card et al. (2020) · McNemar (1947) · Connor (1987) · Wilson (1927) · Benjamini & Hochberg (1995) · Hunter, *MM algorithms for generalized Bradley-Terry models* (2004) · Chiang et al., *Chatbot Arena* (2024) · Polo et al., *tinyBenchmarks* (2024) · Guo et al., *On Calibration of Modern Neural Networks* (2017) · Murphy (1973) · Broder (1997) · Leskovec, Rajaraman & Ullman, *Mining of Massive Datasets* · Krippendorff (2011) · Zheng et al., *Judging LLM-as-a-Judge* (2023).

---

## Author & Canonical Portfolio

Engineered by **Nagarjuna Reddy Kamireddy** (*Lead AI Architect — LLM Evaluation, Agentic AI & GraphRAG*). Released under the [Apache-2.0 License](LICENSE).
- **Architecture Portfolio & Case Studies:** [https://nagarjunak-pixel.github.io/](https://nagarjunak-pixel.github.io/)
- **GitHub:** [@nagarjunak-pixel](https://github.com/nagarjunak-pixel) · **LinkedIn:** [in/nagarjuna-kamireddy](https://linkedin.com/in/nagarjuna-kamireddy)
