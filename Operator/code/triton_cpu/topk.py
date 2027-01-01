"""Threshold-filtered CPU heaps with AVX2 FP16 keys and the original AVX512 FP32 path."""

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import threading

import torch

from . import check_inputs


_PLAN_ID = "r3_o1_topk_half_key_filter"
_ISA = ('avx2', 'f16c', 'avx512_f')
_caps = getattr(torch.cpu, "get_capabilities", dict)()
_HAS_NATIVE_ISA = all(_caps.get(flag, False) for flag in _ISA)
_TRANSFORMS_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", None)
_CPP_SOURCE = r"""
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
struct Node {
    float value;
    int64_t index;
};
struct Better {
    bool largest;
    bool operator()(const Node& a, const Node& b) const noexcept {
        if (a.value == b.value) return a.index < b.index;
        return largest ? a.value > b.value : a.value < b.value;
    }
};
struct alignas(64) Shard {
    Node nodes[64];
    int count;
    bool nonfinite;
};

// Better is the heap comparator, so front() is the worst retained candidate.
inline void offer(Node* heap, int& count, int k, Node node, Better better) {
    if (count < k) {
        heap[count++] = node;
        std::push_heap(heap, heap + count, better);
    } else if (better(node, heap[0])) {
        // Promote the worse child, including index ties, until node fits.
        int hole = 0;
        while (2 * hole + 1 < count) {
            int child = 2 * hole + 1;
            if (child + 1 < count && better(heap[child], heap[child + 1]))
                ++child;
            if (!better(node, heap[child])) break;
            heap[hole] = heap[child];
            hole = child;
        }
        heap[hole] = node;
    }
}

template<bool Half>
inline float read_scalar(const unsigned char* src, int64_t i) {
    if constexpr (Half) {
        uint16_t bits;
        std::memcpy(&bits, src + 2 * i, sizeof(bits));
        return _cvtsh_ss(bits);
    } else {
        float value;
        std::memcpy(&value, src + 4 * i, sizeof(value));
        return value;
    }
}

// Signed compares implement unsigned key order after toggling bit 15.
inline __m256i half_threshold(const Shard& shard, int k, bool largest) {
    if (shard.count < k) return _mm256_set1_epi16(largest ? -32768 : 32767);
    // Every heap entry widened exactly from a finite FP16 value.
    const uint16_t bits = _cvtss_sh(shard.nodes[0].value,
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    uint16_t key = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
    // Either signed zero must pass an inclusive numeric zero threshold.
    if ((bits & 0x7fff) == 0) key = largest ? 0x7fff : 0x8000;
    return _mm256_set1_epi16(static_cast<int>(key) - 0x8000);
}

inline int64_t scan_half(const unsigned char* src, int64_t i, int64_t end,
                         Shard& shard, int k, Better better) {
    const __m256i exponent = _mm256_set1_epi16(0x7c00);
    const __m256i sign = _mm256_set1_epi16(-32768);
    __m256i nonfinite = _mm256_setzero_si256();
    __m256i threshold = half_threshold(shard, k, better.largest);
    for (; i + 16 <= end; i += 16) {
        const __m256i bits = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(src + 2 * i));
        const __m256i bad = _mm256_cmpeq_epi16(_mm256_and_si256(bits, exponent), exponent);
        nonfinite = _mm256_or_si256(nonfinite, bad);

        const __m256i flip = _mm256_or_si256(_mm256_srai_epi16(bits, 15), sign);
        const __m256i key = _mm256_xor_si256(bits, flip);
        const __m256i ordered = _mm256_xor_si256(key, sign);
        const __m256i worse = better.largest ? _mm256_cmpgt_epi16(threshold, ordered)
                                             : _mm256_cmpgt_epi16(ordered, threshold);
        const __m256i reject = _mm256_or_si256(bad, worse);
        // One high-byte bit per word. Visit surviving lanes in increasing index order.
        unsigned candidates = ~static_cast<unsigned>(_mm256_movemask_epi8(reject)) & 0xaaaaaaaau;
        if (!candidates) continue;
        do {
            const int64_t index = i + __builtin_ctz(candidates) / 2;
            candidates &= candidates - 1;
            offer(shard.nodes, shard.count, k, Node{read_scalar<true>(src, index), index}, better);
        } while (candidates);
        // An unchanged heap needs no new FP32-to-FP16 threshold conversion.
        threshold = half_threshold(shard, k, better.largest);
    }
    shard.nonfinite |= _mm256_movemask_epi8(nonfinite) != 0;
    return i;
}

template<bool Half>
int select_impl(const unsigned char* src, unsigned char* values,
                int64_t* indices, int64_t n, int k, bool largest) {
    Shard shards[8] = {};
    const Better better{largest};
    const __m512i magnitude_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512 max_finite = _mm512_set1_ps(std::numeric_limits<float>::max());

    // OMP_NUM_THREADS/OMP_DYNAMIC are inherited; this never changes host state.
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < 8; ++s) {
        Shard& shard = shards[s];
        const int64_t begin = (n * s) / 8;
        const int64_t end = (n * (s + 1)) / 8;
        int64_t i = begin;
        const int64_t initial_end = std::min<int64_t>(end, begin + k);
        for (; i < initial_end; ++i) {
            float value = read_scalar<Half>(src, i);
            if (!std::isfinite(value)) shard.nonfinite = true;
            else offer(shard.nodes, shard.count, k, Node{value, i}, better);
        }
        if constexpr (Half) {
            i = scan_half(src, i, end, shard, k, better);
        } else {
            for (; i + 16 <= end; i += 16) {
                const __m512 vector = _mm512_loadu_ps(reinterpret_cast<const float*>(src + 4 * i));
                const __m512 absolute = _mm512_castsi512_ps(
                    _mm512_and_si512(_mm512_castps_si512(vector), magnitude_mask));
                const int finite = static_cast<int>(_mm512_cmp_ps_mask(absolute, max_finite, _CMP_LE_OQ));
                if (finite != 65535) shard.nonfinite = true;
                int candidates = finite;
                if (shard.count == k) {
                    // This threshold precedes all lane updates. Tightening it can
                    // only make this mask permissive, never omit a valid winner.
                    const __m512 threshold = _mm512_set1_ps(shard.nodes[0].value);
                    const int accepted = largest
                        ? static_cast<int>(_mm512_cmp_ps_mask(vector, threshold, _CMP_GE_OQ))
                        : static_cast<int>(_mm512_cmp_ps_mask(vector, threshold, _CMP_LE_OQ));
                    candidates &= accepted;
                }
                alignas(64) float lanes[16];
                _mm512_store_ps(lanes, vector);
                while (candidates) {
                    const int lane = __builtin_ctz(static_cast<unsigned>(candidates));
                    candidates &= candidates - 1;
                    offer(shard.nodes, shard.count, k, Node{lanes[lane], i + lane}, better);
                }
            }
        }
        for (; i < end; ++i) {
            float value = read_scalar<Half>(src, i);
            if (!std::isfinite(value)) shard.nonfinite = true;
            else offer(shard.nodes, shard.count, k, Node{value, i}, better);
        }
    }
    // The full scan has finished before deciding to execute the original API.
    for (int s = 0; s < 8; ++s) {
        if (shards[s].nonfinite) return 1;
    }
    Node final_heap[64];
    int final_count = 0;
    for (int s = 0; s < 8; ++s) {
        for (int j = 0; j < shards[s].count; ++j) {
            offer(final_heap, final_count, k, shards[s].nodes[j], better);
        }
    }
    if (final_count != k) return 2;
    std::sort(final_heap, final_heap + final_count, better);
    constexpr int bytes = Half ? 2 : 4;
    for (int j = 0; j < k; ++j) {
        indices[j] = final_heap[j].index;
        std::memcpy(values + bytes * j, src + bytes * final_heap[j].index, bytes);
    }
    return 0;
}
} // namespace

extern "C" int topk_filterheap(const void* src, void* values, int64_t* indices,
                                int64_t n, int64_t k, int itemsize, int largest) {
    if (n <= 0 || k <= 0 || k > 64 || k > n) return 2;
    if (itemsize == 2) return select_impl<true>(
        static_cast<const unsigned char*>(src), static_cast<unsigned char*>(values),
        indices, n, static_cast<int>(k), largest != 0);
    if (itemsize == 4) return select_impl<false>(
        static_cast<const unsigned char*>(src), static_cast<unsigned char*>(values),
        indices, n, static_cast<int>(k), largest != 0);
    return 2;
}
"""
_BUILD_FLAGS = ("-std=c++17", "-O3", "-shared", "-fPIC", "-mavx2", "-mf16c", "-mavx512f", "-fopenmp", "-fno-fast-math", "-ffp-contract=off")
_BUILD_COMPILER = "/usr/bin/c++"
_NATIVE_LIBRARY = None
_NATIVE_LOCK = threading.Lock()


def _load_native():
    """Synchronously build/load immutable executable code, never tensor data."""
    global _NATIVE_LIBRARY
    if _NATIVE_LIBRARY is not None:
        return _NATIVE_LIBRARY
    with _NATIVE_LOCK:
        if _NATIVE_LIBRARY is not None:
            return _NATIVE_LIBRARY
        import fcntl

        recipe = _CPP_SOURCE + repr((_BUILD_COMPILER, _BUILD_FLAGS))
        source_hash = hashlib.sha256(recipe.encode("utf-8")).hexdigest()
        base = Path(os.environ.get("TRITON_CACHE_DIR", str(Path(__file__).parent / ".native_cache")))
        directory = base / (_PLAN_ID + "_" + source_hash)
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "topk.cpp"
        library = directory / "topk.so"
        with (directory / "build.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not library.exists():
                source.write_text(_CPP_SOURCE, encoding="utf-8")
                temporary = directory / ("topk_" + str(os.getpid()) + ".so")
                command = [_BUILD_COMPILER, *_BUILD_FLAGS, str(source), "-o", str(temporary)]
                result = subprocess.run(command, capture_output=True, text=True)
                (directory / "build.log").write_text(
                    repr(command) + "\n" + result.stdout + result.stderr, encoding="utf-8")
                if result.returncode:
                    raise RuntimeError("Native topk build failed: " + result.stderr)
                os.replace(temporary, library)
        handle = ctypes.CDLL(str(library))
        handle.topk_filterheap.argtypes = (
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        )
        handle.topk_filterheap.restype = ctypes.c_int
        _NATIVE_LIBRARY = handle
        return handle


def _original_topk(x, k, dim, largest, sorted):
    """Parent two-stage selection for nonfinite long inputs."""
    width = 4096
    n = x.numel()
    if n <= width:
        values, indices = torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
        return values, indices
    rows = (n + width - 1) // width
    padded = x.new_full((rows, width), -float("inf") if largest else float("inf"))
    padded.view(-1)[:n].copy_(x)
    values, indices = torch.topk(padded, k, dim=1, largest=largest, sorted=False)
    indices.add_(torch.arange(rows, device=x.device, dtype=torch.int64)[:, None] * width)
    winners = torch.topk(values.flatten(), k, largest=largest, sorted=True).indices
    original = indices.flatten().gather(0, winners)
    # Real infinities can tie the padding sentinel on a partial final row.
    if n % width and (original >= n).any():
        values, indices = torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
        return values, indices
    return x.gather(0, original), original


def _check_native_status(status):
    if status != 0:
        raise RuntimeError("Native topk returned an invalid internal status")


def topk(x, k, dim=-1, largest=True, sorted=True):
    check_inputs(x)
    if x.ndim != 1 or dim not in (-1, 0) or not 1 <= k <= min(64, x.numel()):
        raise ValueError("Expected a vector and 1 <= k <= min(length, 64)")
    n = x.numel()
    if (n <= 4096 or not _HAS_NATIVE_ISA or type(x) is not torch.Tensor or x.layout != torch.strided
            or x.requires_grad or x.is_neg() or x.is_nested
            or torch.compiler.is_compiling() or torch.jit.is_tracing()
            or torch._is_functional_tensor(x) or torch._is_zerotensor(x)
            or torch._C._is_torch_function_mode_enabled() or torch._C._len_torch_dispatch_stack()
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
            or _TRANSFORMS_ACTIVE is None or _TRANSFORMS_ACTIVE()):
        values, indices = torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
        return values, indices
    values = x.new_empty((k,))
    indices = torch.empty((k,), dtype=torch.int64, device=x.device)
    handle = _load_native()
    status = handle.topk_filterheap(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(values.data_ptr()),
        ctypes.c_void_p(indices.data_ptr()), n, k, x.element_size(), bool(largest),
    )
    if status == 1:
        return _original_topk(x, k, dim, largest, sorted)
    _check_native_status(status)
    return values, indices
