from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from calibra.kernels import DEFAULT_SOURCE, KernelBridge, get_bridge, mix64, stream

NATIVE = KernelBridge(use_native=True)
NUMPY = KernelBridge(use_native=False)


def _ref_mix(z: int) -> int:
    mask = 2**64 - 1
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def test_native_backend_builds() -> None:
    assert NATIVE.is_native, "clang++/g++ is required for the C++20 kernels"
    assert NUMPY.backend == "numpy-fallback"
    assert get_bridge() is get_bridge()


def test_stream_matches_pure_python_reference() -> None:
    seed = 12345
    ref = [_ref_mix((seed + (c + 1) * 0x9E3779B97F4A7C15) & (2**64 - 1)) for c in range(16)]
    assert stream(seed, 0, 16).tolist() == ref
    assert NATIVE.stream(seed, 16).tolist() == ref
    assert NUMPY.stream(seed, 16).tolist() == ref
    assert stream(seed, 5, 3).tolist() == ref[5:8]
    assert mix64(np.array([0], dtype=np.uint64)).tolist() == [0]


@given(
    values=st.lists(st.floats(-5, 5, allow_nan=False), min_size=1, max_size=60),
    reps=st.integers(1, 50),
    seed=st.integers(0, 2**63),
)
@settings(max_examples=60, deadline=None)
def test_bootstrap_means_bit_exact(values: list[float], reps: int, seed: int) -> None:
    a = NATIVE.bootstrap_means(values, reps, seed)
    b = NUMPY.bootstrap_means(values, reps, seed)
    assert np.array_equal(a, b)
    assert np.all(a >= min(values) - 1e-12) and np.all(a <= max(values) + 1e-12)


def test_bootstrap_means_chunking_and_validation() -> None:
    from calibra.kernels import py_bootstrap_means

    v = np.arange(10, dtype=np.float64)
    whole = py_bootstrap_means(v, 25, 3)
    chunked = py_bootstrap_means(v, 25, 3, chunk_elems=30)  # 3 replicates per chunk
    assert np.array_equal(whole, chunked)
    assert np.array_equal(whole, NATIVE.bootstrap_means(v, 25, 3))
    with pytest.raises(ValueError):
        NATIVE.bootstrap_means([], 5, 0)
    with pytest.raises(ValueError):
        NATIVE.bootstrap_means([[1.0, 2.0]], 5, 0)


def test_minhash_bit_exact_including_empty_docs() -> None:
    rng = np.random.default_rng(0)
    hashes = rng.integers(0, 2**63, size=50, dtype=np.uint64)
    offsets = np.array([0, 10, 10, 35, 50], dtype=np.int64)  # doc 1 is empty
    seeds = mix64(np.arange(1, 33, dtype=np.uint64))
    a = NATIVE.minhash(hashes, offsets, seeds)
    b = NUMPY.minhash(hashes, offsets, seeds)
    assert np.array_equal(a, b)
    assert (a[1] == np.iinfo(np.uint64).max).all()
    expected = mix64(hashes[:10, None] ^ seeds[None, :]).min(axis=0)
    assert np.array_equal(a[0], expected)
    empty = NATIVE.minhash(np.zeros(0, dtype=np.uint64), np.array([0, 0], dtype=np.int64), seeds)
    assert (empty == np.iinfo(np.uint64).max).all()


def test_bridge_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not KernelBridge(source=tmp_path / "missing.cpp").is_native
    broken = tmp_path / "csrc" / "broken.cpp"
    broken.parent.mkdir()
    broken.write_text("int main( {")
    assert not KernelBridge(source=broken).is_native
    fresh = tmp_path / "csrc" / "fresh.cpp"
    fresh.write_text(DEFAULT_SOURCE.read_text())
    assert KernelBridge(source=fresh).is_native
    monkeypatch.setenv("CALIBRA_DISABLE_NATIVE", "1")
    assert not KernelBridge().is_native
    monkeypatch.setenv("CALIBRA_DISABLE_NATIVE", "0")
    monkeypatch.setenv("PATH", "")
    assert not KernelBridge().is_native
    assert os.environ["PATH"] == ""
