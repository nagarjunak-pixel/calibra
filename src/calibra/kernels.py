"""SHA-256-cached C++20 kernel bridge with bit-exact NumPy twins.

The random stream is a counter-based SplitMix64: element ``c`` of the stream seeded with ``s`` is
``mix64(s + (c + 1) * GOLDEN)`` in wrapping uint64 arithmetic, which NumPy reproduces exactly.
Bootstrap sums are sequential in both backends (C++ loop vs ``np.cumsum``).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
U64 = npt.NDArray[np.uint64]
I64 = npt.NDArray[np.int64]

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = _REPO_ROOT / "csrc" / "calibra_kernels.cpp"
COMPILE_FLAGS = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC"]

_f64p = ctypes.POINTER(ctypes.c_double)
_u64p = ctypes.POINTER(ctypes.c_uint64)
_i64p = ctypes.POINTER(ctypes.c_int64)


def mix64(z: U64) -> U64:
    """Vectorised SplitMix64 finaliser (wrapping uint64 arithmetic)."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
    out: U64 = z ^ (z >> np.uint64(31))
    return out


def stream(seed: int, start: int, count: int) -> U64:
    """Elements ``start .. start+count-1`` of the counter-based stream for ``seed``."""
    counters = np.arange(start + 1, start + count + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        states = np.uint64(seed % 2**64) + counters * GOLDEN
    return mix64(states)


def py_bootstrap_means(values: F64, reps: int, seed: int, chunk_elems: int = 4_000_000) -> F64:
    n = values.shape[0]
    out = np.empty(reps, dtype=np.float64)
    per_chunk = max(1, chunk_elems // max(n, 1))
    for r0 in range(0, reps, per_chunk):
        r1 = min(reps, r0 + per_chunk)
        idx = (stream(seed, r0 * n, (r1 - r0) * n) % np.uint64(n)).astype(np.int64)
        sampled = values[idx].reshape(r1 - r0, n)
        out[r0:r1] = np.cumsum(sampled, axis=1)[:, -1] / float(n)
    return out


def py_minhash(hashes: U64, offsets: I64, seeds: U64) -> U64:
    n_docs = offsets.shape[0] - 1
    out = np.full((n_docs, seeds.shape[0]), np.iinfo(np.uint64).max, dtype=np.uint64)
    for d in range(n_docs):
        h = hashes[offsets[d] : offsets[d + 1]]
        if h.size:
            out[d] = mix64(h[:, None] ^ seeds[None, :]).min(axis=0)
    return out


class KernelBridge:
    """``use_native=False`` or ``CALIBRA_DISABLE_NATIVE=1`` forces the NumPy twins."""

    def __init__(self, source: Path | None = None, use_native: bool | None = None) -> None:
        self._src = source or DEFAULT_SOURCE
        self._lib: ctypes.CDLL | None = None
        self.backend = "numpy-fallback"
        if use_native is None:
            use_native = os.environ.get("CALIBRA_DISABLE_NATIVE", "0") != "1"
        if use_native:
            self._load()

    @property
    def is_native(self) -> bool:
        return self._lib is not None

    def _load(self) -> None:
        compiler = shutil.which("clang++") or shutil.which("g++")
        if compiler is None or not self._src.exists():
            return
        cache = self._src.parent.parent / ".calibra_cache"
        cache.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(self._src.read_bytes() + " ".join(COMPILE_FLAGS).encode()).hexdigest()[:12]
        ext = "dylib" if platform.system() == "Darwin" else "so"
        lib_path = cache / f"libcalibra_{digest}.{ext}"
        if not lib_path.exists():
            tmp = cache / f"libcalibra_{digest}.{os.getpid()}.tmp"
            proc = subprocess.run(
                [compiler, *COMPILE_FLAGS, str(self._src), "-o", str(tmp)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return
            tmp.replace(lib_path)
        lib = ctypes.CDLL(str(lib_path))
        lib.calibra_bootstrap_means.argtypes = [_f64p, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64, _f64p]
        lib.calibra_bootstrap_means.restype = None
        lib.calibra_stream.argtypes = [ctypes.c_uint64, ctypes.c_int64, _u64p]
        lib.calibra_stream.restype = None
        lib.calibra_minhash.argtypes = [_u64p, _i64p, ctypes.c_int64, _u64p, ctypes.c_int32, _u64p]
        lib.calibra_minhash.restype = None
        self._lib = lib
        self.backend = f"c++20-native ({Path(compiler).name} -O3)"

    def stream(self, seed: int, count: int) -> U64:
        if self._lib is None:
            return stream(seed, 0, count)
        out = np.empty(count, dtype=np.uint64)
        self._lib.calibra_stream(seed % 2**64, count, out.ctypes.data_as(_u64p))
        return out

    def bootstrap_means(self, values: npt.ArrayLike, reps: int, seed: int) -> F64:
        v = np.ascontiguousarray(values, dtype=np.float64)
        if v.ndim != 1 or v.shape[0] == 0:
            raise ValueError("values must be a non-empty 1-D array")
        if self._lib is None:
            return py_bootstrap_means(v, reps, seed)
        out = np.empty(reps, dtype=np.float64)
        self._lib.calibra_bootstrap_means(
            v.ctypes.data_as(_f64p), v.shape[0], reps, seed % 2**64, out.ctypes.data_as(_f64p)
        )
        return out

    def minhash(self, hashes: U64, offsets: I64, seeds: U64) -> U64:
        h = np.ascontiguousarray(hashes, dtype=np.uint64)
        off = np.ascontiguousarray(offsets, dtype=np.int64)
        sd = np.ascontiguousarray(seeds, dtype=np.uint64)
        if self._lib is None:
            return py_minhash(h, off, sd)
        n_docs = off.shape[0] - 1
        out = np.empty((n_docs, sd.shape[0]), dtype=np.uint64)
        hp = h.ctypes.data_as(_u64p) if h.size else None
        self._lib.calibra_minhash(
            hp,
            off.ctypes.data_as(_i64p),
            n_docs,
            sd.ctypes.data_as(_u64p),
            sd.shape[0],
            out.ctypes.data_as(_u64p),
        )
        return out


_BRIDGE: KernelBridge | None = None


def get_bridge() -> KernelBridge:
    global _BRIDGE
    if _BRIDGE is None:
        _BRIDGE = KernelBridge()
    return _BRIDGE
