"""Benchmark contamination detection (MinHash + LSH, n-gram overlap) and judge agreement statistics."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from calibra.kernels import KernelBridge, get_bridge, mix64
from calibra.stats import binom_cdf

U64 = npt.NDArray[np.uint64]
_WORD = re.compile(r"[a-z0-9]+")
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def fnv1a64(data: bytes) -> int:
    h = _FNV_OFFSET
    for byte in data:
        h ^= byte
        h = (h * _FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def shingles(text: str, k: int = 3) -> list[int]:
    """Hashes of distinct word k-shingles (a document shorter than k yields one shingle)."""
    w = words(text)
    if not w:
        return []
    grams = {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}
    return sorted(fnv1a64(g.encode()) for g in grams)


class MinHasher:
    """MinHash signatures (Broder, 1997) with SplitMix64-keyed hash functions."""

    def __init__(
        self, num_perm: int = 128, shingle_k: int = 3, seed: int = 1, bridge: KernelBridge | None = None
    ) -> None:
        if num_perm < 1:
            raise ValueError("num_perm must be >= 1")
        self.num_perm, self.k = num_perm, shingle_k
        self.seeds: U64 = mix64(np.arange(1, num_perm + 1, dtype=np.uint64) * np.uint64(seed))
        self.bridge = bridge or get_bridge()

    def signatures(self, docs: Sequence[str]) -> U64:
        hashed = [shingles(d, self.k) for d in docs]
        offsets = np.zeros(len(docs) + 1, dtype=np.int64)
        np.cumsum([len(h) for h in hashed], out=offsets[1:])
        flat = np.asarray([x for h in hashed for x in h], dtype=np.uint64)
        return self.bridge.minhash(flat, offsets, self.seeds)


def jaccard(a: str, b: str, k: int = 3) -> float:
    sa, sb = set(shingles(a, k)), set(shingles(b, k))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


@dataclass(frozen=True, slots=True)
class ContaminationHit:
    benchmark_index: int
    corpus_index: int
    estimated_jaccard: float
    exact_jaccard: float
    longest_shared_ngram: int


def longest_common_ngram(a: str, b: str) -> int:
    """Length (in words) of the longest contiguous word sequence shared by a and b."""
    wa, wb = words(a), words(b)
    best = 0
    prev = [0] * (len(wb) + 1)
    for i in range(1, len(wa) + 1):
        cur = [0] * (len(wb) + 1)
        for j in range(1, len(wb) + 1):
            if wa[i - 1] == wb[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def detect_contamination(
    benchmark: Sequence[str],
    corpus: Sequence[str],
    threshold: float = 0.5,
    bands: int = 32,
    hasher: MinHasher | None = None,
) -> list[ContaminationHit]:
    """LSH-banded MinHash candidate generation, verified by exact shingle Jaccard >= ``threshold``.

    With ``b`` bands of ``r`` rows a pair of Jaccard ``s`` becomes a candidate with probability
    ``1 - (1 - s^r)^b`` (Leskovec, Rajaraman & Ullman, ch. 3).
    """
    mh = hasher or MinHasher()
    if mh.num_perm % bands != 0:
        raise ValueError("num_perm must be divisible by bands")
    rows = mh.num_perm // bands
    sig_b = mh.signatures(benchmark)
    sig_c = mh.signatures(corpus)
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for ci in range(sig_c.shape[0]):
        for band in range(bands):
            buckets[(band, sig_c[ci, band * rows : (band + 1) * rows].tobytes())].append(ci)
    hits: list[ContaminationHit] = []
    for bi in range(sig_b.shape[0]):
        cands: set[int] = set()
        for band in range(bands):
            cands.update(buckets.get((band, sig_b[bi, band * rows : (band + 1) * rows].tobytes()), ()))
        for ci in sorted(cands):
            exact = jaccard(benchmark[bi], corpus[ci], mh.k)
            if exact >= threshold:
                est = float(np.mean(sig_b[bi] == sig_c[ci]))
                hits.append(
                    ContaminationHit(bi, ci, est, exact, longest_common_ngram(benchmark[bi], corpus[ci]))
                )
    return hits


# ------------------------------------------------------------------------------- agreement


def cohen_kappa(r1: Sequence[object], r2: Sequence[object]) -> float:
    """Cohen's kappa for two raters over the same items (nominal labels)."""
    if len(r1) != len(r2) or not r1:
        raise ValueError("raters must label the same non-empty item set")
    labels = sorted({*r1, *r2}, key=repr)
    n = len(r1)
    po = sum(a == b for a, b in zip(r1, r2, strict=True)) / n
    pe = sum((list(r1).count(c) / n) * (list(r2).count(c) / n) for c in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha(data: Sequence[Sequence[float | None]], level: str = "nominal") -> float:
    """Krippendorff's alpha for raters x items with missing values (``None``).

    ``level`` is ``nominal`` (0/1 disagreement) or ``interval`` (squared difference).
    """
    if level not in ("nominal", "interval"):
        raise ValueError("level must be 'nominal' or 'interval'")

    def delta(x: float, y: float) -> float:
        return float(x != y) if level == "nominal" else (x - y) ** 2

    units: list[list[float]] = []
    n_items = len(data[0]) if data else 0
    for j in range(n_items):
        vals = [row[j] for row in data if row[j] is not None]
        if len(vals) >= 2:
            units.append([float(v) for v in vals if v is not None])
    pairable = [v for u in units for v in u]
    n = len(pairable)
    if n < 2:
        raise ValueError("need at least two pairable values")
    do = (
        sum(
            sum(delta(a, b) for ia, a in enumerate(u) for ib, b in enumerate(u) if ia != ib) / (len(u) - 1)
            for u in units
        )
        / n
    )
    de = sum(delta(a, b) for ia, a in enumerate(pairable) for ib, b in enumerate(pairable) if ia != ib) / (
        n * (n - 1)
    )
    return 1.0 if de == 0 else 1.0 - do / de


@dataclass(frozen=True, slots=True)
class PositionBias:
    consistent_rate: float
    first_position_wins: int
    second_position_wins: int
    p_value: float


def position_bias(verdict_ab: Sequence[str], verdict_ba: Sequence[str]) -> PositionBias:
    """LLM-as-judge order sensitivity (Zheng et al., 2023).

    ``verdict_ab[i]`` is the judge's pick ("A", "B" or "tie") with answers shown in order (A, B),
    and ``verdict_ba[i]`` the pick with the order swapped, expressed in the *original* labels.
    Inconsistent pairs that favour whichever answer was shown first are tested with an exact
    binomial sign test.
    """
    if len(verdict_ab) != len(verdict_ba) or not verdict_ab:
        raise ValueError("need equal-length, non-empty verdict lists")
    consistent = first = second = 0
    for x, y in zip(verdict_ab, verdict_ba, strict=True):
        if x == y:
            consistent += 1
        elif x == "A" and y == "B":
            first += 1  # picked whichever answer was presented first both times
        elif x == "B" and y == "A":
            second += 1
    n = first + second
    p = 1.0 if n == 0 else min(1.0, 2.0 * binom_cdf(min(first, second), n))
    return PositionBias(consistent / len(verdict_ab), first, second, p)
