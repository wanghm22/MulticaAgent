"""AVX2 min/max with exact FP16 order keys and whole-input signed-zero fallback."""

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import threading

import torch

from . import check_inputs

_PLAN_ID = "r3_o1_aminmax_half_integer_keys"
_ISA = ('avx2', 'f16c')
_caps = getattr(torch.cpu, "get_capabilities", dict)()
_HAS_NATIVE_ISA = all(_caps.get(flag, False) for flag in _ISA)
_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_COMPILER = "/usr/bin/c++"
_FLAGS = ('-std=c++17', '-O3', '-shared', '-fPIC', '-mavx2', '-mf16c', '-fopenmp', '-fno-fast-math', '-ffp-contract=off')
_LINK_FLAGS = ()
_CPP_SOURCE = r'''

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

template<bool Half>
static inline __m256 read8(const unsigned char* src, std::int64_t i) noexcept {
    if constexpr (Half) return _mm256_cvtph_ps(_mm_loadu_si128(
        reinterpret_cast<const __m128i*>(src + 2 * i)));
    else return _mm256_loadu_ps(reinterpret_cast<const float*>(src + 4 * i));
}

template<bool Half>
static inline float read1(const unsigned char* src, std::int64_t i) noexcept {
    if constexpr (Half) {
        std::uint16_t bits;
        std::memcpy(&bits, src + 2 * i, sizeof(bits));
        return _cvtsh_ss(bits);
    } else {
        float value;
        std::memcpy(&value, src + 4 * i, sizeof(value));
        return value;
    }
}

template<bool Half>
static inline void write1(unsigned char* dst, std::int64_t row, float value,
                          bool nan) noexcept {
    if constexpr (Half) {
        const std::uint16_t bits = nan ? std::uint16_t(0x7e00)
            : _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        std::memcpy(dst + 2 * row, &bits, sizeof(bits));
    } else {
        if (nan) {
            const std::uint32_t bits = 0x7fc00000;
            std::memcpy(dst + 4 * row, &bits, sizeof(bits));
        } else std::memcpy(dst + 4 * row, &value, sizeof(value));
    }
}

template<bool Half>
static inline int reduce_row(const unsigned char* src, unsigned char* low,
                             unsigned char* high, std::int64_t row,
                             std::int64_t width) noexcept {
    const __m256 pinf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 ninf = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 vlow = pinf, vhigh = ninf;
    bool has_nan = false;
    std::int64_t col = 0;
    const std::int64_t offset = row * width;
    for (; col + 8 <= width; col += 8) {
        const __m256 value = read8<Half>(src, offset + col);
        const __m256 nan = _mm256_cmp_ps(value, value, _CMP_UNORD_Q);
        has_nan |= _mm256_movemask_ps(nan) != 0;
        vlow = _mm256_min_ps(vlow, _mm256_blendv_ps(value, pinf, nan));
        vhigh = _mm256_max_ps(vhigh, _mm256_blendv_ps(value, ninf, nan));
    }
    alignas(32) float lanes_low[8], lanes_high[8];
    _mm256_store_ps(lanes_low, vlow);
    _mm256_store_ps(lanes_high, vhigh);
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    for (int lane = 0; lane < 8; ++lane) {
        if (lanes_low[lane] < lo) lo = lanes_low[lane];
        if (lanes_high[lane] > hi) hi = lanes_high[lane];
    }
    for (; col < width; ++col) {
        const float value = read1<Half>(src, offset + col);
        if (std::isnan(value)) has_nan = true;
        else {
            if (value < lo) lo = value;
            if (value > hi) hi = value;
        }
    }
    write1<Half>(low, row, lo, has_nan);
    write1<Half>(high, row, hi, has_nan);
    return !has_nan && (lo == 0.0f || hi == 0.0f);
}

// Fold sixteen unsigned keys down to one. Complementing all keys turns a
// maximum into a minimum, so both endpoints can use the same instruction.
static inline std::uint16_t min_key(__m256i keys) noexcept {
    const __m128i pairs = _mm_min_epu16(_mm256_castsi256_si128(keys),
                                        _mm256_extracti128_si256(keys, 1));
    return _mm_extract_epi16(_mm_minpos_epu16(pairs), 0);
}

static inline std::uint16_t from_key(std::uint16_t key) noexcept {
    return key ^ ((key & 0x8000) ? 0x8000 : 0xffff);
}

template<>
inline int reduce_row<true>(const unsigned char* src, unsigned char* low,
                            unsigned char* high, std::int64_t row,
                            std::int64_t width) noexcept {
    const unsigned char* base = src + 2 * row * width;
    const __m256i ones = _mm256_set1_epi16(-1);
    const __m256i sign = _mm256_set1_epi16(-32768);
    const __m256i magnitude = _mm256_set1_epi16(0x7fff);
    const __m256i infinity = _mm256_set1_epi16(0x7c00);
    __m256i vlow = ones, vhigh = _mm256_setzero_si256();
    __m256i nan_seen = _mm256_setzero_si256();
    std::int64_t col = 0;
    for (; col + 16 <= width; col += 16) {
        const __m256i bits = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(base + 2 * col));
        // A magnitude above infinity has all exponent bits and a nonzero mantissa.
        const __m256i nan = _mm256_cmpgt_epi16(_mm256_and_si256(bits, magnitude), infinity);
        nan_seen = _mm256_or_si256(nan_seen, nan);
        // Reverse the negative encodings and move nonnegatives above them.
        const __m256i flip = _mm256_or_si256(_mm256_srai_epi16(bits, 15), sign);
        const __m256i key = _mm256_xor_si256(bits, flip);
        vlow = _mm256_min_epu16(vlow, _mm256_or_si256(nan, key));
        vhigh = _mm256_max_epu16(vhigh, _mm256_andnot_si256(nan, key));
    }
    bool has_nan = _mm256_movemask_epi8(nan_seen) != 0;
    std::uint16_t lo = min_key(vlow);
    std::uint16_t hi = min_key(_mm256_xor_si256(vhigh, ones)) ^ 0xffff;
    for (; col < width; ++col) {
        std::uint16_t bits;
        std::memcpy(&bits, base + 2 * col, sizeof(bits));
        if ((bits & 0x7fff) > 0x7c00) {
            has_nan = true;
            continue;
        }
        const std::uint16_t key = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
        if (key < lo) lo = key;
        if (key > hi) hi = key;
    }
    const std::uint16_t lo_bits = has_nan ? 0x7e00 : from_key(lo);
    const std::uint16_t hi_bits = has_nan ? 0x7e00 : from_key(hi);
    std::memcpy(low + 2 * row, &lo_bits, sizeof(lo_bits));
    std::memcpy(high + 2 * row, &hi_bits, sizeof(hi_bits));
    // Keys distinguish zero signs. Let the original full tensor path break ties.
    return !has_nan && ((lo_bits & 0x7fff) == 0 || (hi_bits & 0x7fff) == 0);
}

template<bool Half>
static int run(const unsigned char* src, unsigned char* low, unsigned char* high,
               std::int64_t rows, std::int64_t width) {
    int has_zero = 0;
    if (rows >= 64) {
        #pragma omp parallel for schedule(static) reduction(|:has_zero)
        for (std::int64_t row = 0; row < rows; ++row)
            has_zero |= reduce_row<Half>(src, low, high, row, width);
    } else {
        for (std::int64_t row = 0; row < rows; ++row)
            has_zero |= reduce_row<Half>(src, low, high, row, width);
    }
    return has_zero;
}

extern "C" int aminmax_native(const void* src, void* low, void* high,
                               std::int64_t rows, std::int64_t width, int itemsize) {
    if (itemsize == 2) return run<true>(static_cast<const unsigned char*>(src),
        static_cast<unsigned char*>(low), static_cast<unsigned char*>(high), rows, width);
    return run<false>(static_cast<const unsigned char*>(src),
        static_cast<unsigned char*>(low), static_cast<unsigned char*>(high), rows, width);
}

'''

_LIBRARY = None
_NATIVE_LOCK = threading.Lock()


def _load_native():
    """Synchronously build and load code; never retain input/output data."""
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    with _NATIVE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        module = Path(__file__).resolve()
        recipe = module.read_bytes() + repr((_COMPILER, _FLAGS, _LINK_FLAGS)).encode()
        digest = hashlib.sha256(recipe).hexdigest()
        cache = Path(os.environ.get("TRITON_CACHE_DIR", str(module.parent / ".native_cache")))
        directory = cache / _PLAN_ID / digest
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "kernel.cpp"
        shared = directory / "kernel.so"
        with (directory / "build.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not shared.exists():
                source.write_text(_CPP_SOURCE, encoding="utf-8")
                temporary = directory / ("kernel_" + str(os.getpid()) + ".so")
                command = [_COMPILER, *_FLAGS, str(source), "-o", str(temporary), *_LINK_FLAGS]
                result = subprocess.run(command, capture_output=True, text=True,
                                        env=dict(os.environ, TMPDIR=str(directory)))
                (directory / "build.log").write_text(
                    repr(command) + "\n" + result.stdout + result.stderr, encoding="utf-8")
                result.check_returncode()
                os.replace(temporary, shared)
        library = ctypes.CDLL(str(shared))
        function = library.aminmax_native
        function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        function.restype = ctypes.c_int
        _LIBRARY = library
        return library


def aminmax(x, dim=-1, keepdim=False):
    check_inputs(x)
    if x.ndim == 0 or dim not in (-1, x.ndim - 1) or x.size(-1) > 4096:
        raise ValueError("Expected a last-axis reduction with width <= 4096")
    if (not _HAS_NATIVE_ISA or type(x) is not torch.Tensor or x.layout != torch.strided
            or x.requires_grad or x.is_neg() or x.is_nested
            or torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch._is_functional_tensor(x) or torch._is_zerotensor(x)
            or torch._C._is_torch_function_mode_enabled() or torch._C._len_torch_dispatch_stack()
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
            or _TRANSFORMS_ACTIVE is None or _TRANSFORMS_ACTIVE()):
        low, high = torch.aminmax(x, dim=dim, keepdim=keepdim)
        return low, high
    width = x.size(-1)
    rows = x.numel() // width
    low = x.new_empty((rows,))
    high = x.new_empty((rows,))
    has_zero = _load_native().aminmax_native(
        x.data_ptr(), low.data_ptr(), high.data_ptr(), rows, width, x.element_size())
    # Retain seed-exact signed-zero tie handling on the complete original tensor.
    if has_zero:
        low, high = torch.aminmax(x, dim=dim, keepdim=keepdim)
        return low, high
    shape = x.shape[:-1] + ((1,) if keepdim else ())
    return low.reshape(shape), high.reshape(shape)
