"""CPU matrix-vector product: four AVX2 FP32 FMA chains per row.

The complete C++ implementation and reproducible build recipe live in this file.
Only compiled code is cached. Inputs, conversions and output storage are per call.
"""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import torch

from . import check_inputs


_PLAN_ID = "v1_r2_o2_mv_native_simd4"
_FLAGS = (
    "-std=c++17", "-O3", "-shared", "-fPIC", "-mavx2", "-mf16c", "-mfma",
    "-fopenmp", "-fno-fast-math", "-ffp-contract=off",
)
_CPP = r'''
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>

template <bool Half>
static inline __m256 read8(const void* pointer, std::int64_t offset) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(pointer);
    if constexpr (Half) {
        const __m128i h = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(bytes + offset * 2));
        return _mm256_cvtph_ps(h);
    } else {
        return _mm256_loadu_ps(reinterpret_cast<const float*>(bytes + offset * 4));
    }
}

template <bool Half>
static inline float read1(const void* pointer, std::int64_t offset) noexcept {
    const auto* bytes = static_cast<const unsigned char*>(pointer);
    if constexpr (Half) {
        std::uint16_t bits;
        std::memcpy(&bits, bytes + offset * 2, sizeof(bits));
        return _cvtsh_ss(bits);
    } else {
        float value;
        std::memcpy(&value, bytes + offset * 4, sizeof(value));
        return value;
    }
}

static inline float horizontal_sum(__m256 lanes) noexcept {
    const __m128 lo = _mm256_castps256_ps128(lanes);
    const __m128 hi = _mm256_extractf128_ps(lanes, 1);
    __m128 total = _mm_add_ps(lo, hi);
    total = _mm_hadd_ps(total, total);
    total = _mm_hadd_ps(total, total);
    return _mm_cvtss_f32(total);
}

template <bool Half>
static inline void row_product(const void* a, const void* x, void* y,
                               std::int64_t row, std::int64_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    const std::int64_t row_start = row * n;
    std::int64_t col = 0;
    // Each load is wholly within the row and the original vector.
    for (; col + 32 <= n; col += 32) {
        acc0 = _mm256_fmadd_ps(read8<Half>(a, row_start + col),
                              read8<Half>(x, col), acc0);
        acc1 = _mm256_fmadd_ps(read8<Half>(a, row_start + col + 8),
                              read8<Half>(x, col + 8), acc1);
        acc2 = _mm256_fmadd_ps(read8<Half>(a, row_start + col + 16),
                              read8<Half>(x, col + 16), acc2);
        acc3 = _mm256_fmadd_ps(read8<Half>(a, row_start + col + 24),
                              read8<Half>(x, col + 24), acc3);
    }
    const __m256 pair01 = _mm256_add_ps(acc0, acc1);
    const __m256 pair23 = _mm256_add_ps(acc2, acc3);
    float total = horizontal_sum(_mm256_add_ps(pair01, pair23));
    // Scalar reads use memcpy and never cross the final element boundary.
    for (; col < n; ++col) {
        total = std::fma(read1<Half>(a, row_start + col), read1<Half>(x, col), total);
    }
    auto* bytes = static_cast<unsigned char*>(y);
    if constexpr (Half) {
        const std::uint16_t bits = _cvtss_sh(
            total, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        std::memcpy(bytes + row * 2, &bits, sizeof(bits));
    } else {
        std::memcpy(bytes + row * 4, &total, sizeof(total));
    }
}

template <bool Half>
static void run_rows(const void* a, const void* x, void* y,
                     std::int64_t m, std::int64_t n) noexcept {
    if (m >= 64) {
        // Thread count, dynamic policy and affinity are inherited, never set here.
        #pragma omp parallel for schedule(static)
        for (std::int64_t row = 0; row < m; ++row) {
            row_product<Half>(a, x, y, row, n);
        }
    } else {
        for (std::int64_t row = 0; row < m; ++row) {
            row_product<Half>(a, x, y, row, n);
        }
    }
}

extern "C" void mv_native(const void* a, const void* x, void* y,
                          std::int64_t m, std::int64_t n, int half) noexcept {
    if (half) {
        run_rows<true>(a, x, y, m, n);
    } else {
        run_rows<false>(a, x, y, m, n);
    }
}
'''
_LIBRARY = None


def _load_native():
    """Synchronously build/load immutable code; never retain a tensor or pointer."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    module = Path(__file__).resolve()
    code_hash = hashlib.sha256(module.read_bytes()).hexdigest()
    cache_base = Path(os.environ.get("TRITON_CACHE_DIR", str(module.parent / ".native_cache")))
    build_dir = cache_base / _PLAN_ID / code_hash
    build_dir.mkdir(parents=True, exist_ok=True)
    source = build_dir / "mv_native.cpp"
    shared = build_dir / "mv_native.so"
    with (build_dir / "build.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not shared.exists():
            source.write_text(_CPP, encoding="utf-8")
            temporary = build_dir / ("mv_native." + str(os.getpid()) + ".so")
            command = ["/usr/bin/c++", *_FLAGS, str(source), "-o", str(temporary)]
            build_environment = dict(os.environ, TMPDIR=str(build_dir))
            result = subprocess.run(command, capture_output=True, text=True, env=build_environment)
            (build_dir / "build.log").write_text(
                "command: " + " ".join(command) + "\n" + result.stdout + result.stderr,
                encoding="utf-8",
            )
            result.check_returncode()
            os.replace(temporary, shared)
    library = ctypes.CDLL(str(shared))
    library.mv_native.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    library.mv_native.restype = None
    _LIBRARY = library
    return library


def mv(a, x):
    check_inputs(a, x)
    m, n = a.shape
    if x.shape != (n,):
        raise ValueError("Expected (m,n) @ (n,)")
    y = a.new_empty((m,))
    _load_native().mv_native(
        a.data_ptr(), x.data_ptr(), y.data_ptr(), m, n, int(a.dtype == torch.float16),
    )
    return y
