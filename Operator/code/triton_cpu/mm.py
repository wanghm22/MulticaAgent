"""Adapted from triton-cpu v3.8.0, python/tutorials/cpu/03-matrix-multiplication.py."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import torch


_PLAN_ID = "r2_o0_mm_m4n64"
_FLAGS = (
    "-std=c++17", "-O3", "-shared", "-fPIC", "-mavx2", "-mf16c",
    "-fopenmp", "-fno-fast-math", "-ffp-contract=off", "-mavx512f", "-mfma",
)
_CPP = r'''
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <algorithm>

static inline float read_half(const unsigned char* src, std::int64_t offset) noexcept {
    std::uint16_t bits;
    std::memcpy(&bits, src + 2 * offset, sizeof(bits));
    return _cvtsh_ss(bits);
}

#ifdef __AVX512F__
// Copy 1..15 half words with bounded scalar chunks. Fixed sizes keep the
// compiler from spilling K accumulators around a variable-length memcpy.
static inline void copy_tail(void* dst, const void* src, int valid) noexcept {
    auto* out = static_cast<unsigned char*>(dst);
    const auto* in = static_cast<const unsigned char*>(src);
    if (valid & 8) { std::memcpy(out, in, 16); out += 16; in += 16; }
    if (valid & 4) { std::memcpy(out, in, 8); out += 8; in += 8; }
    if (valid & 2) { std::memcpy(out, in, 4); out += 4; in += 4; }
    if (valid & 1) { std::memcpy(out, in, 2); }
}

static inline __m512 read_half16(const unsigned char* src, std::int64_t offset,
                                 int valid) noexcept {
    if (valid == 16) {
        return _mm512_cvtph_ps(_mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(src + 2 * offset)));
    }
    if (valid == 0) return _mm512_setzero_ps();
    // Stage only the remaining half words, even on the last row of B.
    alignas(32) std::uint16_t lanes[16] = {};
    copy_tail(lanes, src + 2 * offset, valid);
    return _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
}

static inline void write_half16(unsigned char* dst, std::int64_t offset,
                                __m512 values, int valid) noexcept {
    if (valid == 0) return;
    const __m256i half = _mm512_cvtps_ph(
        values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    if (valid == 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * offset), half);
    } else {
        alignas(32) std::uint16_t lanes[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), half);
        copy_tail(dst + 2 * offset, lanes, valid);
    }
}

// Keep N tail staging out of the K loop for full tiles.
template <bool FullN>
static inline void tile_m4n64(const unsigned char* a, const unsigned char* b,
                             unsigned char* c, std::int64_t m0,
                             std::int64_t n0, std::int64_t m,
                             std::int64_t n, std::int64_t k) noexcept {
    const int valid_rows = static_cast<int>(std::min<std::int64_t>(4, m - m0));
    const int count0 = FullN ? 16 : static_cast<int>(std::max<std::int64_t>(
        0, std::min<std::int64_t>(16, n - n0 - 0)));
    const int count1 = FullN ? 16 : static_cast<int>(std::max<std::int64_t>(
        0, std::min<std::int64_t>(16, n - n0 - 16)));
    const int count2 = FullN ? 16 : static_cast<int>(std::max<std::int64_t>(
        0, std::min<std::int64_t>(16, n - n0 - 32)));
    const int count3 = FullN ? 16 : static_cast<int>(std::max<std::int64_t>(
        0, std::min<std::int64_t>(16, n - n0 - 48)));
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
    // Every active output follows the parent increasing-K FP32 FMA chain.
    // Four B vectors reuse each converted A scalar across 64 columns.
    for (std::int64_t q = 0; q < k; ++q) {
        const __m512 b0 = read_half16(b, q * n + n0 + 0, count0);
        const __m512 b1 = read_half16(b, q * n + n0 + 16, count1);
        const __m512 b2 = read_half16(b, q * n + n0 + 32, count2);
        const __m512 b3 = read_half16(b, q * n + n0 + 48, count3);
        const __m512 a0 = _mm512_set1_ps(read_half(a, m0 * k + q));
        c00 = _mm512_fmadd_ps(a0, b0, c00);
        c01 = _mm512_fmadd_ps(a0, b1, c01);
        c02 = _mm512_fmadd_ps(a0, b2, c02);
        c03 = _mm512_fmadd_ps(a0, b3, c03);
        if (valid_rows > 1) {
            const __m512 a1 = _mm512_set1_ps(read_half(a, (m0 + 1) * k + q));
            c10 = _mm512_fmadd_ps(a1, b0, c10);
            c11 = _mm512_fmadd_ps(a1, b1, c11);
            c12 = _mm512_fmadd_ps(a1, b2, c12);
            c13 = _mm512_fmadd_ps(a1, b3, c13);
        }
        if (valid_rows > 2) {
            const __m512 a2 = _mm512_set1_ps(read_half(a, (m0 + 2) * k + q));
            c20 = _mm512_fmadd_ps(a2, b0, c20);
            c21 = _mm512_fmadd_ps(a2, b1, c21);
            c22 = _mm512_fmadd_ps(a2, b2, c22);
            c23 = _mm512_fmadd_ps(a2, b3, c23);
        }
        if (valid_rows > 3) {
            const __m512 a3 = _mm512_set1_ps(read_half(a, (m0 + 3) * k + q));
            c30 = _mm512_fmadd_ps(a3, b0, c30);
            c31 = _mm512_fmadd_ps(a3, b1, c31);
            c32 = _mm512_fmadd_ps(a3, b2, c32);
            c33 = _mm512_fmadd_ps(a3, b3, c33);
        }
    }
    write_half16(c, m0 * n + n0 + 0, c00, count0);
    write_half16(c, m0 * n + n0 + 16, c01, count1);
    write_half16(c, m0 * n + n0 + 32, c02, count2);
    write_half16(c, m0 * n + n0 + 48, c03, count3);
    if (valid_rows > 1) {
        write_half16(c, (m0 + 1) * n + n0 + 0, c10, count0);
        write_half16(c, (m0 + 1) * n + n0 + 16, c11, count1);
        write_half16(c, (m0 + 1) * n + n0 + 32, c12, count2);
        write_half16(c, (m0 + 1) * n + n0 + 48, c13, count3);
    }
    if (valid_rows > 2) {
        write_half16(c, (m0 + 2) * n + n0 + 0, c20, count0);
        write_half16(c, (m0 + 2) * n + n0 + 16, c21, count1);
        write_half16(c, (m0 + 2) * n + n0 + 32, c22, count2);
        write_half16(c, (m0 + 2) * n + n0 + 48, c23, count3);
    }
    if (valid_rows > 3) {
        write_half16(c, (m0 + 3) * n + n0 + 0, c30, count0);
        write_half16(c, (m0 + 3) * n + n0 + 16, c31, count1);
        write_half16(c, (m0 + 3) * n + n0 + 32, c32, count2);
        write_half16(c, (m0 + 3) * n + n0 + 48, c33, count3);
    }
}

static constexpr int tile_cols = 64;
#else
static constexpr int tile_cols = 16;

static inline __m256 read_half8(const unsigned char* src, std::int64_t offset,
                                int valid) noexcept {
    if (valid == 8) {
        return _mm256_cvtph_ps(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + 2 * offset)));
    }
    // The final N tile never reads beyond the last valid column of B.
    alignas(32) float lanes[8] = {};
    for (int lane = 0; lane < valid; ++lane) {
        lanes[lane] = read_half(src, offset + lane);
    }
    return _mm256_load_ps(lanes);
}

static inline void write_half8(unsigned char* dst, std::int64_t offset,
                               __m256 values, int valid) noexcept {
    const __m128i half = _mm256_cvtps_ph(
        values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    if (valid == 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2 * offset), half);
    } else if (valid > 0) {
        alignas(16) std::uint16_t lanes[8];
        _mm_store_si128(reinterpret_cast<__m128i*>(lanes), half);
        std::memcpy(dst + 2 * offset, lanes, 2 * valid);
    }
}

static inline void tile_m4n16(const unsigned char* a, const unsigned char* b,
                             unsigned char* c, std::int64_t m0,
                             std::int64_t n0, std::int64_t m,
                             std::int64_t n, std::int64_t k) noexcept {
    const int valid_rows = static_cast<int>(std::min<std::int64_t>(4, m - m0));
    const int count0 = static_cast<int>(std::min<std::int64_t>(8, n - n0));
    const int count1 = static_cast<int>(std::max<std::int64_t>(
        0, std::min<std::int64_t>(8, n - n0 - 8)));
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    // Every active output follows one FP32 FMA chain in increasing K order.
    // Each converted B vector feeds all four valid output rows.
    for (std::int64_t q = 0; q < k; ++q) {
        const __m256 b0 = read_half8(b, q * n + n0, count0);
        const __m256 b1 = read_half8(b, q * n + n0 + 8, count1);
        const __m256 a0 = _mm256_set1_ps(read_half(a, m0 * k + q));
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);
        if (valid_rows > 1) {
            const __m256 a1 = _mm256_set1_ps(read_half(a, (m0 + 1) * k + q));
            c10 = _mm256_fmadd_ps(a1, b0, c10);
            c11 = _mm256_fmadd_ps(a1, b1, c11);
        }
        if (valid_rows > 2) {
            const __m256 a2 = _mm256_set1_ps(read_half(a, (m0 + 2) * k + q));
            c20 = _mm256_fmadd_ps(a2, b0, c20);
            c21 = _mm256_fmadd_ps(a2, b1, c21);
        }
        if (valid_rows > 3) {
            const __m256 a3 = _mm256_set1_ps(read_half(a, (m0 + 3) * k + q));
            c30 = _mm256_fmadd_ps(a3, b0, c30);
            c31 = _mm256_fmadd_ps(a3, b1, c31);
        }
    }
    write_half8(c, m0 * n + n0, c00, count0);
    write_half8(c, m0 * n + n0 + 8, c01, count1);
    if (valid_rows > 1) {
        write_half8(c, (m0 + 1) * n + n0, c10, count0);
        write_half8(c, (m0 + 1) * n + n0 + 8, c11, count1);
    }
    if (valid_rows > 2) {
        write_half8(c, (m0 + 2) * n + n0, c20, count0);
        write_half8(c, (m0 + 2) * n + n0 + 8, c21, count1);
    }
    if (valid_rows > 3) {
        write_half8(c, (m0 + 3) * n + n0, c30, count0);
        write_half8(c, (m0 + 3) * n + n0 + 8, c31, count1);
    }
}

#endif

extern "C" void mm_half_native(const void* a, const void* b, void* c,
                               std::int64_t m, std::int64_t n,
                               std::int64_t k) noexcept {
    const std::int64_t row_tiles = (m + 3) / 4;
    const std::int64_t col_tiles = (n + tile_cols - 1) / tile_cols;
    // Team size and affinity are inherited. The barrier completes all writes.
    #pragma omp parallel for schedule(static)
    for (std::int64_t task = 0; task < row_tiles * col_tiles; ++task) {
        const auto* ap = static_cast<const unsigned char*>(a);
        const auto* bp = static_cast<const unsigned char*>(b);
        auto* cp = static_cast<unsigned char*>(c);
        const auto m0 = (task / col_tiles) * 4;
        const auto n0 = (task % col_tiles) * tile_cols;
#ifdef __AVX512F__
        if (n - n0 >= tile_cols) {
            tile_m4n64<true>(ap, bp, cp, m0, n0, m, n, k);
        } else {
            tile_m4n64<false>(ap, bp, cp, m0, n0, m, n, k);
        }
#else
        tile_m4n16(ap, bp, cp, m0, n0, m, n, k);
#endif
    }
}
'''
_LIBRARY = None


def _load_native():
    """Build immutable code synchronously; cache no tensor data or pointers."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    module = Path(__file__).resolve()
    cache_base = Path(os.environ.get("TRITON_CACHE_DIR", str(module.parent / ".native_cache")))
    # Compile only for the detected ISA and separate the two code caches.
    caps = getattr(torch.cpu, "get_capabilities", dict)()
    wide = caps.get("avx512_f", False)
    flags = _FLAGS if wide else tuple(f for f in _FLAGS if f != "-mavx512f")
    compiler = str(Path("/usr/bin/c++").resolve())
    compiler_version = subprocess.check_output([compiler, "--version"])
    isa = "avx512f" if wide else "avx2"
    code_hash = hashlib.sha256(
        module.read_bytes() + compiler.encode() + compiler_version
        + repr(flags).encode() + isa.encode()
    ).hexdigest()
    build_dir = cache_base / _PLAN_ID / code_hash / isa
    build_dir.mkdir(parents=True, exist_ok=True)
    source = build_dir / "mm_native.cpp"
    shared = build_dir / "mm_native.so"
    with (build_dir / "build.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not shared.exists():
            source.write_text(_CPP, encoding="utf-8")
            temporary = build_dir / ("mm_native." + str(os.getpid()) + ".so")
            command = [compiler, *flags, str(source), "-o", str(temporary)]
            build_environment = dict(os.environ, TMPDIR=str(build_dir))
            result = subprocess.run(command, capture_output=True, text=True, env=build_environment)
            (build_dir / "build.log").write_text(
                "command: " + " ".join(command) + "\n" + result.stdout + result.stderr,
                encoding="utf-8",
            )
            result.check_returncode()
            os.replace(temporary, shared)
    library = ctypes.CDLL(str(shared))
    library.mm_half_native.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ]
    library.mm_half_native.restype = None
    _LIBRARY = library
    return library


import triton
import triton.language as tl

from . import check_inputs


@triton.jit
def _mm_cpu(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(a + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0.0)
        y = tl.load(b + k[:, None] * N + cols[None, :],
                    (k[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(x.to(tl.float32), y.to(tl.float32), acc, input_precision="ieee")
    tl.store(c + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


def mm(a, b):
    check_inputs(a, b)
    m, k = a.shape
    if b.ndim != 2 or b.size(0) != k:
        raise ValueError("Expected (m,k) @ (k,n)")
    n = b.size(1)
    if m * n >= 2**31:
        raise ValueError("Output exceeds int32 offsets")
    c = a.new_empty((m, n))
    if a.dtype == torch.float16:
        _load_native().mm_half_native(
            a.data_ptr(), b.data_ptr(), c.data_ptr(), m, n, k,
        )
        return c
    grid = (triton.cdiv(n, 32), triton.cdiv(m, 8))
    _mm_cpu[grid](a, b, c, m, n, k, BM=8, BN=32, BK=16)
    return c
