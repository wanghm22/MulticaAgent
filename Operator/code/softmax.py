# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

import flag_gems  # noqa: F401  (register CPU backend; per iter3 rule)
from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_non_inner"))
@triton.jit
def softmax_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_k = ext.program_id(1)
    pid_m = ext.program_id(0)

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)
    nan = tl.full((), 0x7FC00000, tl.uint32).to(tl.float32, bitcast=True)

    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = pid_m * N * K + n_offsets[:, None] * K + k_offsets
        mask = (n_offsets[:, None] < N) & (k_offsets < K)
        input_ptrs = input_ptr + offset
        # Reduce in fp32: some triton backends (e.g. Cambricon MLU) reject
        # fp16/bf16 in tl.exp, and fp32 accumulation is more accurate anyway.
        inp = tl.load(input_ptrs, mask=mask, other=0.0).to(tl.float32)
        finite = mask & (inp > float("-inf")) & (inp < float("inf"))
        has_nan = tl.max((mask & (inp != inp)).to(tl.int32), 0) != 0
        has_pos_inf = tl.max((mask & (inp == float("inf"))).to(tl.int32), 0) != 0
        has_finite = tl.max(finite.to(tl.int32), 0) != 0
        bad = has_nan | has_pos_inf | ~has_finite
        m = tl.where(bad, 0.0, tl.max(tl.where(finite, inp, float("-inf")), 0))
        contribute = finite & ~bad[None, :]
        safe_inp = tl.where(contribute, inp, m[None, :])
        e = tl.where(contribute, tl.exp(safe_inp - m[None, :]), 0.0)
        z = tl.where(bad, 1.0, tl.sum(e, 0))
        out = tl.where(bad[None, :], nan, e / z[None, :]).to(output_ptr.dtype.element_ty)
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_N, TILE_K], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_N, TILE_K], value=0.0, dtype=tl.float32)
        has_nan = tl.full([TILE_N, TILE_K], False, tl.int1)
        has_pos_inf = tl.full([TILE_N, TILE_K], False, tl.int1)
        has_finite = tl.full([TILE_N, TILE_K], False, tl.int1)

        # specialization does not improve performance inn this example, as tested
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            offsets = pid_m * N * K + n_offsets[:, None] * K + k_offsets
            mask = (n_offsets[:, None] < N) & (k_offsets < K)
            inp = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            finite = mask & (inp > float("-inf")) & (inp < float("inf"))
            has_nan = has_nan | (mask & (inp != inp))
            has_pos_inf = has_pos_inf | (mask & (inp == float("inf")))
            new_has_finite = has_finite | finite
            m_new = tl.maximum(m, tl.where(finite, inp, float("-inf")))
            m_safe = tl.where(new_has_finite, m_new, 0.0)
            # Select operands before exp; lanes without finite data stay defined.
            old_scale = tl.where(
                has_finite, tl.exp(tl.where(has_finite, m, m_safe) - m_safe), 0.0
            )
            new_exp = tl.where(
                finite, tl.exp(tl.where(finite, inp, m_safe) - m_safe), 0.0
            )
            z = z * old_scale + new_exp
            m = m_new
            has_finite = new_has_finite

        row_nan = tl.max(has_nan.to(tl.int32), 0) != 0
        row_pos_inf = tl.max(has_pos_inf.to(tl.int32), 0) != 0
        row_finite = tl.max(has_finite.to(tl.int32), 0) != 0
        bad = row_nan | row_pos_inf | ~row_finite
        m_reduced = tl.where(bad, 0.0, tl.max(m, 0))  # (TILE_K,)
        contribute = has_finite & ~bad[None, :]
        safe_m = tl.where(contribute, m, m_reduced[None, :])
        scale = tl.where(contribute, tl.exp(safe_m - m_reduced[None, :]), 0.0)
        z = tl.where(bad, 1.0, tl.sum(z * scale, 0))
        m = m_reduced

        # specialization does not improve performance inn this example, as tested
        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            offsets = pid_m * N * K + n_offsets[:, None] * K + k_offsets
            mask = (n_offsets[:, None] < N) & (k_offsets[None, :] < K)
            inp = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            finite = mask & (inp > float("-inf")) & (inp < float("inf"))
            contribute = finite & ~bad[None, :]
            safe_inp = tl.where(contribute, inp, m[None, :])
            e = tl.where(contribute, tl.exp(safe_inp - m[None, :]), 0.0)
            o = tl.where(bad[None, :], nan, e / z[None, :])
            tl.store(output_ptr + offsets, o.to(output_ptr.dtype.element_ty), mask=mask)


@triton.jit
def next_multiple_of(a, b):
    # the smallest x>=a that x%b ==0
    return tl.cdiv(a, b) * b


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit
def softmax_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = pid_m * N + n_offsets
        input_ptrs = input_ptr + offset
        mask = n_offsets < N
        # Reduce in fp32: some triton backends (e.g. Cambricon MLU) reject
        # fp16/bf16 in tl.exp, and fp32 accumulation is more accurate anyway.
        inp = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(inp, 0)
        e = tl.exp(inp - m)
        z = tl.sum(e, 0)
        out = (e / z).to(output_ptr.dtype.element_ty)
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_N], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_N], value=0.0, dtype=tl.float32)
        input_ptr += pid_m * N
        output_ptr += pid_m * N

        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, previous_multiple, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets)
            m_new = tl.maximum(m, inp)
            # it is possible that there are -inf's in the input
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new
        # specialize the last iteration
        for start_n in range(previous_multiple, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(input_ptr + n_offsets, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, inp)
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new

        m_reduced = tl.max(m, 0)
        z = tl.sum(z * tl.exp(m - m_reduced), 0)
        m = m_reduced

        previous_multiple = prev_multiple_of(N, TILE_N)
        # specialize the first iteration
        for start_n in range(0, TILE_N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(
                input_ptr + n_offsets,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            )
            o = tl.exp(inp - m) / z
            tl.store(output_ptr + n_offsets, o, mask=mask)
        for start_n in range(TILE_N, N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets, eviction_policy="evict_first")
            o = tl.exp(inp - m) / z
            tl.store(output_ptr + n_offsets, o)


# Candidate: iter3_P42_softmax_two_pass
# Plan P42: classic stable fp32 two-pass softmax per row (max pass, then
# normalize pass; NO online rescaling) with several rows' load/reduce state
# merged into one program.  Each CTA owns TILE_M rows and walks them as
# TILE_M/2 independent row PAIRS: both rows of a pair are loaded up front,
# then their max -> exp -> sum -> store dependency chains are interleaved in
# the loop body.  Two independent chains in flight per iteration fill the
# reduction dependency bubbles (Judge: stallB 65.9%, IPC 0.345 from the
# serial max->exp->sum chains of the single-row structure).
# Measured on K3 (1024x1024 fp16): this dual-chain mask-free structure at
# TILE_M=16, grid=64, num_warps=4 is the fastest known point (1.12 ms vs
# 1.34 ms rowbatch baseline).  2D masked tiles are forbidden (11-21 ms).
# EVEN constexpr specialization: when the wrapper guarantees N == BLOCK_N
# and M % TILE_M == 0, ALL masks are dropped (unmasked 1D vector
# loads/stores) -- the measured fast path.  The general path keeps full
# tail masks (n < N and r < M), so any N (non-pow2, < 16 via BLOCK_N>=16)
# and any M are correct.
# K3 launch guard: the spine launcher silently drops programs when a grid
# dim exceeds ~512; the wrapper caps every launch at <= 256 programs.
# Each row independently tracks NaN, +inf and finite evidence. Bad rows
# write a bitcast NaN constant directly; exp operands and divisors remain
# safe. Finite rows explicitly exclude -inf and padding from the sum.
@libentry()
@triton.jit
def softmax_kernel_inner_two_pass(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = ext.program_id(0)
    n_offsets = tl.arange(0, BLOCK_N)
    nmask = n_offsets < N
    nan = tl.full((), 0x7FC00000, tl.uint32).to(tl.float32, bitcast=True)
    for i in range(TILE_M // 2):
        r0 = pid * TILE_M + 2 * i
        r1 = r0 + 1
        offs0 = r0 * N + n_offsets
        offs1 = r1 * N + n_offsets
        if EVEN:
            # Two independent load chains issued back to back.
            inp0 = tl.load(input_ptr + offs0).to(tl.float32)
            inp1 = tl.load(input_ptr + offs1).to(tl.float32)
            # All lanes are valid; keep the two evidence/reduction chains separate.
            finite0 = (inp0 > float("-inf")) & (inp0 < float("inf"))
            finite1 = (inp1 > float("-inf")) & (inp1 < float("inf"))
            class0 = tl.where(((inp0 != inp0) | (inp0 == float("inf"))), 2, tl.where(finite0, 1, 0))
            class1 = tl.where(((inp1 != inp1) | (inp1 == float("inf"))), 2, tl.where(finite1, 1, 0))
            bad0 = tl.max(class0, 0) != 1
            bad1 = tl.max(class1, 0) != 1
            m0 = tl.where(bad0, 0.0, tl.max(tl.where(finite0, inp0, float("-inf")), 0))
            m1 = tl.where(bad1, 0.0, tl.max(tl.where(finite1, inp1, float("-inf")), 0))
            contribute0 = finite0 & ~bad0
            contribute1 = finite1 & ~bad1
            e0 = tl.where(contribute0, tl.exp(tl.where(contribute0, inp0, m0) - m0), 0.0)
            e1 = tl.where(contribute1, tl.exp(tl.where(contribute1, inp1, m1) - m1), 0.0)
            z0 = tl.where(bad0, 1.0, tl.sum(e0, 0))
            z1 = tl.where(bad1, 1.0, tl.sum(e1, 0))
            o0 = tl.where(bad0, nan, e0 / z0)
            o1 = tl.where(bad1, nan, e1 / z1)
            tl.store(output_ptr + offs0, o0.to(output_ptr.dtype.element_ty))
            tl.store(output_ptr + offs1, o1.to(output_ptr.dtype.element_ty))
        else:
            mask0 = nmask & (r0 < M)
            mask1 = nmask & (r1 < M)
            inp0 = tl.load(input_ptr + offs0, mask=mask0, other=0.0).to(
                tl.float32
            )
            inp1 = tl.load(input_ptr + offs1, mask=mask1, other=0.0).to(
                tl.float32
            )
            finite0 = mask0 & (inp0 > float("-inf")) & (inp0 < float("inf"))
            finite1 = mask1 & (inp1 > float("-inf")) & (inp1 < float("inf"))
            class0 = tl.where((mask0 & ((inp0 != inp0) | (inp0 == float("inf")))), 2, tl.where(finite0, 1, 0))
            class1 = tl.where((mask1 & ((inp1 != inp1) | (inp1 == float("inf")))), 2, tl.where(finite1, 1, 0))
            bad0 = tl.max(class0, 0) != 1
            bad1 = tl.max(class1, 0) != 1
            m0 = tl.where(bad0, 0.0, tl.max(tl.where(finite0, inp0, float("-inf")), 0))
            m1 = tl.where(bad1, 0.0, tl.max(tl.where(finite1, inp1, float("-inf")), 0))
            contribute0 = finite0 & ~bad0
            contribute1 = finite1 & ~bad1
            e0 = tl.where(contribute0, tl.exp(tl.where(contribute0, inp0, m0) - m0), 0.0)
            e1 = tl.where(contribute1, tl.exp(tl.where(contribute1, inp1, m1) - m1), 0.0)
            z0 = tl.where(bad0, 1.0, tl.sum(e0, 0))
            z1 = tl.where(bad1, 1.0, tl.sum(e1, 0))
            o0 = tl.where(bad0, nan, e0 / z0)
            o1 = tl.where(bad1, nan, e1 / z1)
            tl.store(
                output_ptr + offs0, o0.to(output_ptr.dtype.element_ty), mask=mask0
            )
            tl.store(
                output_ptr + offs1, o1.to(output_ptr.dtype.element_ty), mask=mask1
            )


# Fallback for shapes the pair kernel must not take (N > 4096, or M so large
# that ceil(M / TILE_M) would exceed the 256-program launch cap): per-row
# STREAMING two-pass over TILE_N chunks (pass 1: online max/sum state, pass
# 2: normalize + store), rows walked TILE_M at a time with an outer stride
# so grid stays <= 256 for arbitrarily large M.  Not benchmarked; correctness
# only.  Tail chunks and tail rows are fully masked.
@libentry()
@triton.jit
def softmax_kernel_inner_rowbatch_stream(
    output_ptr,
    input_ptr,
    M,
    N,
    NUM_CTAS,
    TILE_N: tl.constexpr,
    TILE_M: tl.constexpr,
):
    pid_m = ext.program_id(0)
    nan = tl.full((), 0x7FC00000, tl.uint32).to(tl.float32, bitcast=True)
    for rb in range(pid_m * TILE_M, M, NUM_CTAS * TILE_M):
        for i in range(TILE_M):
            r = rb + i
            rmask = r < M
            base = r * N
            # pass 1: streaming max + sum (vector state, reduced at the end)
            m_vec = tl.full([TILE_N], value=float("-inf"), dtype=tl.float32)
            z_vec = tl.full([TILE_N], value=0.0, dtype=tl.float32)
            has_nan = tl.full([TILE_N], False, tl.int1)
            has_pos_inf = tl.full([TILE_N], False, tl.int1)
            has_finite = tl.full([TILE_N], False, tl.int1)
            for start_n in range(0, N, TILE_N):
                n_offsets = start_n + tl.arange(0, TILE_N)
                mask = (n_offsets < N) & rmask
                inp = tl.load(input_ptr + base + n_offsets, mask=mask, other=0.0).to(tl.float32)
                finite = mask & (inp > float("-inf")) & (inp < float("inf"))
                has_nan = has_nan | (mask & (inp != inp))
                has_pos_inf = has_pos_inf | (mask & (inp == float("inf")))
                new_has_finite = has_finite | finite
                m_new = tl.maximum(m_vec, tl.where(finite, inp, float("-inf")))
                m_safe = tl.where(new_has_finite, m_new, 0.0)
                old_scale = tl.where(
                    has_finite, tl.exp(tl.where(has_finite, m_vec, m_safe) - m_safe), 0.0
                )
                new_exp = tl.where(
                    finite, tl.exp(tl.where(finite, inp, m_safe) - m_safe), 0.0
                )
                z_vec = z_vec * old_scale + new_exp
                m_vec = m_new
                has_finite = new_has_finite
            row_nan = tl.max(has_nan.to(tl.int32), 0) != 0
            row_pos_inf = tl.max(has_pos_inf.to(tl.int32), 0) != 0
            row_finite = tl.max(has_finite.to(tl.int32), 0) != 0
            bad = row_nan | row_pos_inf | ~row_finite
            m = tl.where(bad, 0.0, tl.max(m_vec, 0))
            contribute = has_finite & ~bad
            safe_m = tl.where(contribute, m_vec, m)
            scale = tl.where(contribute, tl.exp(safe_m - m), 0.0)
            z = tl.where(bad, 1.0, tl.sum(z_vec * scale, 0))
            # pass 2: normalize + store
            for start_n in range(0, N, TILE_N):
                n_offsets = start_n + tl.arange(0, TILE_N)
                mask = (n_offsets < N) & rmask
                inp = tl.load(input_ptr + base + n_offsets, mask=mask, other=0.0).to(tl.float32)
                finite = mask & (inp > float("-inf")) & (inp < float("inf"))
                contribute = finite & ~bad
                e = tl.where(contribute, tl.exp(tl.where(contribute, inp, m) - m), 0.0)
                o = tl.where(bad, nan, e / z)
                tl.store(
                    output_ptr + base + n_offsets,
                    o.to(output_ptr.dtype.element_ty),
                    mask=mask,
                )


# ------------------------  backward -------------------------------
@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_non_inner"),
    key=[
        "M",
        "N",
        "K",
    ],
)
@triton.heuristics(runtime.get_heuristic_config("softmax_backward_non_inner"))
@triton.jit
def softmax_backward_kernel_non_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    offsets_k = pid_k * TILE_K + tl.arange(0, TILE_K)

    if ONE_TILE_PER_CTA:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        mask = (offsets_n < N)[:, None] & (offsets_k < K)
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
        scale = tl.sum(out_tile * out_grad_tile, axis=0)
        in_grad_tile = out_tile * (out_grad_tile - scale[None, :])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        scale = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask, other=0).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
            scale += out_tile * out_grad_tile
            offsets_n += TILE_N
            offsets += TILE_N * K
        scale = tl.sum(scale, axis=0)  # (TILE_K)

        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask, other=0).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
            in_grad_tile = out_tile * (out_grad_tile - scale[None, :])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            offsets_n += TILE_N
            offsets += TILE_N * K


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_inner"),
    key=["M", "N"],
)
@triton.heuristics(
    values=runtime.get_heuristic_config("softmax_backward_inner"),
)
@triton.jit
def softmax_backward_kernel_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        mask = (m_offsets[:, None] < M) & (n_offsets < N)
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
        scale = tl.sum(out_tile * out_grad_tile, 1)
        in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        scale = tl.zeros([TILE_M, TILE_N], dtype=tl.float32)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, other=0, eviction_policy="evict_last"
            ).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
            scale += out_tile * out_grad_tile
            n_offsets += TILE_N
            offsets += TILE_N
        scale = tl.sum(scale, 1)  # (TILE_M,)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, other=0, eviction_policy="evict_first"
            ).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0).to(tl.float32)
            in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            n_offsets += TILE_N
            offsets += TILE_N


def softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS SOFTMAX_OUT")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"

    dtype = torch.float32 if half_to_float else self.dtype
    if out.dtype != dtype:
        raise RuntimeError(f"_softmax.out: expected out dtype {dtype}, got {out.dtype}")
    input_shape = tuple(self.shape)
    input_numel = self.numel()
    # Storage bases include partial, disjoint and zero-length output views.
    # Tensor data_ptr() equality would miss views with different offsets.
    # Complete the original-dtype snapshot before any output resize or write;
    # K3 CPU clone/kernel calls execute synchronously in this path.
    if (
        input_numel != 0
        and self.device == out.device
        and self.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()
    ):
        self = self.clone(memory_format=torch.contiguous_format)
    if tuple(out.shape) != input_shape:
        out.resize_(input_shape)
    if input_numel == 0:
        return out
    requested_out = out
    if not out.is_contiguous():
        out = torch.empty(self.shape, dtype=dtype, device=self.device)

    dim = dim % self.ndim
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    self = self.contiguous()
    K = self.numel() // M // N

    with torch_device_fn.device(self.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            softmax_kernel_non_inner[grid](
                out,
                self,
                M,
                N,
                K,
            )
        else:
            # Dual row-pair two-pass kernel (see softmax_kernel_inner_two_pass).
            # BLOCK_N covers the whole row in one vector (arange >= 16 always;
            # clamped to >= 32 because on spine a 16-wide fp32 max/exp/sum
            # reduction chain silently produces all-NaN — verified on RV);
            # TILE_M (even) rows per CTA -> grid = ceil(M / TILE_M) = 64 for
            # the 1024x1024 benchmark.  The K3 spine launcher silently drops
            # programs when a grid dim exceeds ~512, so every launch is capped
            # at <= 256 programs; oversized shapes fall back to the streaming
            # rowbatch kernel, which is correct for any M and N.
            block_n = max(32, triton.next_power_of_2(N))
            tile_m = min(16, max(2, triton.next_power_of_2(triton.cdiv(M, 64))))
            if tile_m % 2 == 1:
                tile_m += 1
            grid0 = triton.cdiv(M, tile_m)
            if N <= 4096 and grid0 <= 256:
                even = (block_n == N) and (M % tile_m == 0)
                softmax_kernel_inner_two_pass[(grid0, 1, 1)](
                    out,
                    self,
                    M,
                    N,
                    TILE_M=tile_m,
                    BLOCK_N=block_n,
                    EVEN=even,
                    num_warps=4,
                )
            else:
                TILE_M = 4
                num_ctas = min(triton.cdiv(M, TILE_M), 256)
                softmax_kernel_inner_rowbatch_stream[(num_ctas, 1, 1)](
                    out,
                    self,
                    M,
                    N,
                    num_ctas,
                    TILE_N=1024,
                    TILE_M=TILE_M,
                    num_warps=4,
                )
    if requested_out is not out:
        requested_out.copy_(out)
    return requested_out


# SM-R3-PAIR-REPAIR: gate inspects original functional input; out uses repaired parent.
@triton.jit
def _softmax_round3_pair(X, Y, N: tl.constexpr, TM: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, N).to(tl.int64)
    for pair in range(TM // 2):
        row0 = pid * TM + pair.to(tl.int64) * 2
        row1 = row0 + 1
        offs0 = row0 * N + cols
        offs1 = row1 * N + cols
        x0 = tl.load(X + offs0).to(tl.float32)
        x1 = tl.load(X + offs1).to(tl.float32)
        m0 = tl.max(x0, 0)
        m1 = tl.max(x1, 0)
        m0 = tl.where(m0 == float("-inf"), 0.0, m0)
        m1 = tl.where(m1 == float("-inf"), 0.0, m1)
        e0 = tl.exp(x0 - m0)
        e1 = tl.exp(x1 - m1)
        z0 = tl.sum(e0, 0)
        z1 = tl.sum(e1, 0)
        tl.store(Y + offs0, (e0 / z0).to(Y.dtype.element_ty))
        tl.store(Y + offs1, (e1 / z1).to(Y.dtype.element_ty))


@triton.jit
def _softmax_round3_repair(XB, YB, Y, N: tl.constexpr, TM: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, N).to(tl.int64)
    for i in range(TM):
        row = pid * TM + i.to(tl.int64)
        offsets = row * N + cols
        # XB is an equal-width view of the original X, including its offset.
        # Never read the temporary probabilities produced by the pair kernel.
        raw = tl.load(XB + offsets)
        mag = raw & tl.full((), 0x7FFF, tl.uint16)
        max_mag = tl.max(mag.to(tl.int32), 0)
        if max_mag >= 0x7C00:
            x = raw.to(tl.float16, bitcast=True).to(tl.float32)
            finite = (x > float("-inf")) & (x < float("inf"))
            exceptional = (x != x) | (x == float("inf"))
            row_class = tl.where(exceptional, 2, tl.where(finite, 1, 0))
            bad = tl.max(row_class, 0) != 1
            if bad:
                # No floating-point arithmetic on the canonical-NaN path.
                tl.store(YB + offsets, tl.full((N,), 0x7E00, tl.uint16))
            else:
                # finite/-inf mixture: excluded lanes see exp(0), then zero.
                m = tl.max(tl.where(finite, x, float("-inf")), 0)
                safe_x = tl.where(finite, x, m)
                e = tl.where(finite, tl.exp(safe_x - m), 0.0)
                z = tl.sum(e, 0)
                tl.store(Y + offsets, (e / z).to(Y.dtype.element_ty))


def _softmax_round3_gate(x, dim, half_to_float):
    # Inspect the caller's original layout. No value-dependent host decision.
    if (x.device.type != "cpu" or x.dtype != torch.float16
            or half_to_float or x.ndim < 1 or not x.is_contiguous()):
        return False
    if not -x.ndim <= dim < x.ndim or dim % x.ndim != x.ndim - 1:
        return False
    n = x.shape[-1]
    if n not in (32, 64, 128, 256, 512, 1024, 2048, 4096):
        return False
    m = x.numel() // n
    return 16 <= m <= 1024 and m % 16 == 0



def softmax(self, dim, half_to_float=False):
    logger.debug("GEMS SOFTMAX")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"

    dtype = torch.float32 if half_to_float else self.dtype
    out = torch.empty(self.shape, dtype=dtype, device=self.device)
    if _softmax_round3_gate(self, dim, half_to_float):
        n = self.shape[-1]
        m = self.numel() // n
        # Fresh output storage guarantees no exact or partial input alias.
        # K3's synchronous CPU launch contract completes F before P, and P
        # before return; neither kernel is dispatched from a background worker.
        with torch_device_fn.device(self.device):
            _softmax_round3_pair[(m // 16,)](
                self, out, N=n, TM=16, num_warps=4,
            )
            _softmax_round3_repair[(m // 16,)](
                self.view(torch.uint16), out.view(torch.uint16), out,
                N=n, TM=16, num_warps=4,
            )
        return out
    return softmax_out(self, dim, half_to_float, out=out)


def softmax_backward_out(grad_output, output, dim, input_dtype, *, grad_input):
    logger.debug("GEMS SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    grad_output = grad_output.contiguous()
    output = output.contiguous()
    if tuple(grad_input.shape) != tuple(output.shape):
        grad_input.resize_(output.shape)
    if grad_input.dtype != input_dtype:
        raise RuntimeError(
            f"_softmax_backward_data.out: expected grad_input dtype {input_dtype}, got {grad_input.dtype}"
        )
    if output.numel() == 0:
        return grad_input
    requested_grad_input = grad_input
    if not grad_input.is_contiguous():
        grad_input = torch.empty(output.shape, dtype=input_dtype, device=output.device)
    K = output.numel() // M // N

    with torch_device_fn.device(grad_input.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            softmax_backward_kernel_non_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
                K,
            )
        else:
            grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
            softmax_backward_kernel_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
            )
    if requested_grad_input is not grad_input:
        requested_grad_input.copy_(grad_input)
    return requested_grad_input


def softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS SOFTMAX_BACKWARD")
    in_grad = torch.empty(output.shape, dtype=input_dtype, device=output.device)
    return softmax_backward_out(
        grad_output, output, dim, input_dtype, grad_input=in_grad
    )
