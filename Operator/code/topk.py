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
import math
import operator

import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


# TK-BASE: Designer section 6, before any counted optimization round.
# Grid programs are CPU tasks, not GPU cores. Every task walks its owned tiles.


@triton.jit
def _row_base(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    rest = row
    base = tl.full(row.shape, 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        base += (rest % SHAPE[d]) * STRIDES[d]
        rest = rest // SHAPE[d]
    return base


@triton.jit
def _comparison_value(value, BF16: tl.constexpr):
    if BF16:
        # BF16 storage is uint16 throughout: no BF16 LLVM vector operations.
        return (value.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    else:
        return value


@triton.jit
def _state_pack(value):
    # The structured-pointer prepass treats non-bool integer loop tensors as
    # potential address state. Carry data bits in floating SSA types instead.
    # These carriers are only selected/bitcast; never do floating arithmetic.
    if value.dtype.is_int():
        if value.dtype.primitive_bitwidth == 64:
            return value.to(tl.float64, bitcast=True)
        elif value.dtype.primitive_bitwidth == 32:
            return value.to(tl.float32, bitcast=True)
        else:
            return value.to(tl.uint32).to(tl.float32, bitcast=True)
    else:
        return value


@triton.jit
def _state_unpack(state, DTYPE: tl.constexpr):
    if DTYPE.is_int():
        if DTYPE.primitive_bitwidth >= 32:
            return state.to(DTYPE, bitcast=True)
        else:
            return state.to(tl.uint32, bitcast=True).to(DTYPE)
    else:
        return state


@triton.jit
def _class(value, alive, LARGEST: tl.constexpr, FLOAT: tl.constexpr):
    if FLOAT:
        nan = value != value
        if LARGEST:
            cls = tl.where(nan, 2, 1)
        else:
            cls = tl.where(nan, 1, 2)
    else:
        cls = tl.full(value.shape, 1, tl.int32)
    return tl.where(alive, cls, 0)


@triton.jit
def _better(av, ai, aok, bv, bi, bok,
            LARGEST: tl.constexpr, FLOAT: tl.constexpr, BF16: tl.constexpr):
    av = _comparison_value(av, BF16)
    bv = _comparison_value(bv, BF16)
    ac = _class(av, aok, LARGEST, FLOAT)
    bc = _class(bv, bok, LARGEST, FLOAT)
    if FLOAT:
        same = (av == bv) | ((av != av) & (bv != bv))
    else:
        same = av == bv
    if LARGEST:
        better_number = av > bv
    else:
        better_number = av < bv
    return aok & ((ac > bc) | ((ac == bc) &
                   (better_number | (same & (ai < bi)))))


@triton.jit
def _or_bits(a, b):
    return a | b


@triton.jit
def _reduce_best(value, index, alive,
                 LARGEST: tl.constexpr, FLOAT: tl.constexpr, BF16: tl.constexpr,
                 LOW: tl.constexpr, HIGH: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr):
    compare = _comparison_value(value, BF16)
    cls = _class(compare, alive, LARGEST, FLOAT)
    best_class = tl.max(cls, axis=1)
    same_class = alive & (cls == best_class[:, None])
    if FLOAT:
        nan = compare != compare
    else:
        nan = tl.full((BM, BS), False, tl.int1)
    numeric = same_class & ~nan
    if LARGEST:
        identity = tl.full((), LOW, compare.dtype)
        best_number = tl.max(tl.where(numeric, compare, identity), axis=1)
    else:
        identity = tl.full((), HIGH, compare.dtype)
        best_number = tl.min(tl.where(numeric, compare, identity), axis=1)
    matches = same_class & (nan | (compare == best_number[:, None]))
    best_index = tl.min(tl.where(matches, index, 9223372036854775807), axis=1)
    ok = best_class > 0
    # Original axis indices are unique among live candidates. Only that winner
    # contributes bits, preserving signed zero, NaN payloads and 64-bit values.
    if value.dtype.primitive_bitwidth == 64:
        bits = value.to(tl.uint64, bitcast=True)
    elif value.dtype.primitive_bitwidth == 32:
        bits = value.to(tl.uint32, bitcast=True)
    elif value.dtype.primitive_bitwidth == 16:
        bits = value.to(tl.uint16, bitcast=True)
    else:
        bits = value.to(tl.uint8, bitcast=True)
    selected = matches & (index == best_index[:, None])
    # Empty rows reduce all-zero integer bits to defined value 0, with OK=False.
    best_bits = tl.reduce(tl.where(selected, bits, tl.full((), 0, bits.dtype)),
                          axis=1, combine_fn=_or_bits)
    best_value = best_bits.to(value.dtype, bitcast=True)
    return best_value, best_index, ok


@triton.jit
def _segments(X, V, I, OK, R, N, S, K: tl.constexpr, AXIS_STRIDE,
              SHAPE: tl.constexpr, STRIDES: tl.constexpr,
              LARGEST: tl.constexpr, FLOAT: tl.constexpr, BF16: tl.constexpr,
              LOW: tl.constexpr, HIGH: tl.constexpr,
              BM: tl.constexpr, BS: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(R * S, BM), tl.num_programs(0)):
        job = tile.to(tl.int64) * BM + tl.arange(0, BM)
        row = job // S
        segment = job % S
        index = segment[:, None] * BS + tl.arange(0, BS)[None, :]
        alive = (row[:, None] < R) & (index < N)
        base = _row_base(row, SHAPE, STRIDES)
        value = tl.load(X + base[:, None] + index * AXIS_STRIDE, mask=alive, other=0)
        for rank in range(K):
            v, i, ok = _reduce_best(value, index, alive, LARGEST, FLOAT, BF16, LOW, HIGH, BM, BS)
            dest = job * K + rank
            tl.store(V + dest, v, mask=job < R * S)
            tl.store(I + dest, i, mask=job < R * S)
            tl.store(OK + dest, ok.to(tl.uint8), mask=job < R * S)
            alive = alive & (index != i[:, None])


@triton.jit
def _merge(CV, CI, CO, V, I, OK, R, CHILD_S, S, K: tl.constexpr,
           LARGEST: tl.constexpr, FLOAT: tl.constexpr, BF16: tl.constexpr,
           LOW: tl.constexpr, HIGH: tl.constexpr,
           BM: tl.constexpr, BS: tl.constexpr, FAN: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(R * S, BM), tl.num_programs(0)):
        job = tile.to(tl.int64) * BM + tl.arange(0, BM)
        row = job // S
        parent = job % S
        u = tl.arange(0, BS)[None, :]
        child = parent[:, None] * FAN + u // K
        offset = (row[:, None] * CHILD_S + child) * K + u % K
        mask = (row[:, None] < R) & (u < FAN * K) & (child < CHILD_S)
        value = tl.load(CV + offset, mask=mask, other=0)
        index = tl.load(CI + offset, mask=mask, other=0)
        alive = mask & (tl.load(CO + offset, mask=mask, other=0) != 0)
        for rank in range(K):
            v, i, ok = _reduce_best(value, index, alive, LARGEST, FLOAT, BF16, LOW, HIGH, BM, BS)
            dest = job * K + rank
            tl.store(V + dest, v, mask=job < R * S)
            tl.store(I + dest, i, mask=job < R * S)
            tl.store(OK + dest, ok.to(tl.uint8), mask=job < R * S)
            alive = alive & (index != i[:, None])


@triton.jit(do_not_specialize=["rank"])
def _large_k_one(X, V, I, CV, CI, CO, PV, PI, PO, rank,
                 R: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 C: tl.constexpr, S: tl.constexpr, AXIS_STRIDE: tl.constexpr,
                 SHAPE: tl.constexpr, STRIDES: tl.constexpr,
                 FIRST: tl.constexpr, LEAF: tl.constexpr, ROOT: tl.constexpr,
                 LARGEST: tl.constexpr, FLOAT: tl.constexpr, BF16: tl.constexpr,
                 LOW: tl.constexpr, HIGH: tl.constexpr,
                 BM: tl.constexpr, BS: tl.constexpr, FAN: tl.constexpr):
    # One rank/level per synchronous K3 CPU call. Only the tile induction
    # crosses a loop backedge; no rank/strip loop or carried candidate state.
    rank = rank.to(tl.int64)
    for tile in range(tl.program_id(0), tl.cdiv(R * S, BM), tl.num_programs(0)):
        job = tile.to(tl.int64) * BM + tl.arange(0, BM)
        row = job // S
        part = job % S
        rv = row < R
        u = tl.arange(0, BS)[None, :]
        if LEAF:
            index = part[:, None] * BS + u
            mask = rv[:, None] & (index < N)
            base = _row_base(row, SHAPE, STRIDES)
            value = tl.load(X + base[:, None] + index * AXIS_STRIDE,
                            mask=mask, other=0)
            alive = mask
            if not FIRST:
                # FIRST is static: rank zero has neither prev address nor load.
                previous = row * K + (rank - 1)
                pv = tl.load(V + previous, mask=rv, other=0)
                pi = tl.load(I + previous, mask=rv, other=0)
                alive = mask & _better(
                    pv[:, None], pi[:, None], rv[:, None],
                    value, index, mask, LARGEST, FLOAT, BF16,
                )
        else:
            child = part[:, None] * FAN + u
            mask = rv[:, None] & (u < FAN) & (child < C)
            # Each layer is compact: C is the child row stride, not capacity S0.
            offset = row[:, None] * C + child
            value = tl.load(CV + offset, mask=mask, other=0)
            index = tl.load(CI + offset, mask=mask, other=0)
            alive = mask & (tl.load(CO + offset, mask=mask, other=0) != 0)
        v, i, ok = _reduce_best(value, index, alive, LARGEST, FLOAT, BF16,
                                LOW, HIGH, BM, BS)
        if ROOT:
            # True public output stride K, independent of local selection size 1.
            dest = row * K + rank
            tl.store(V + dest, v, mask=rv)
            tl.store(I + dest, i, mask=rv)
        else:
            dest = row * S + part
            tl.store(PV + dest, v, mask=rv)
            tl.store(PI + dest, i, mask=rv)
            tl.store(PO + dest, ok.to(tl.uint8), mask=rv)



# TK-R1-PACK: K3 CPU tasks with private immutable keys and bool rank state.
@triton.jit
def _topk_pack16(raw, index, valid, BITS: tl.constexpr, LARGEST: tl.constexpr):
    raw = raw.to(tl.int64)  # uint16 zero extension; all shifts stay positive.
    safe_index = tl.where(valid, index, 0)
    magnitude = raw & 32767
    nan = magnitude > 31744
    canonical = tl.where(magnitude == 0, 0, raw)
    ascending = tl.where((canonical & 32768) != 0,
                         canonical ^ 65535, canonical ^ 32768)
    if LARGEST:
        priority = tl.where(nan, 65535, ascending)
    else:
        priority = tl.where(nan, 1, ascending ^ 65535)
    reverse_index = ((1 << BITS) - 1) - safe_index
    key = (((priority << BITS) | reverse_index) << 16) | raw
    return tl.where(valid, key, 0)


@triton.jit
def _topk_packed_level(X, Child, Next, V, I,
                       R: tl.constexpr, N: tl.constexpr,
                       CHILD_S: tl.constexpr, S: tl.constexpr,
                       K: tl.constexpr, BITS: tl.constexpr,
                       LEAF: tl.constexpr, ROOT: tl.constexpr,
                       LARGEST: tl.constexpr, BM: tl.constexpr,
                       WIDTH: tl.constexpr, FAN: tl.constexpr):
    for tile in tl.range(tl.program_id(0), tl.cdiv(R * S, BM),
                         tl.num_programs(0), num_stages=1, loop_unroll_factor=1):
        job = tile.to(tl.int64) * BM + tl.arange(0, BM)
        row = job // S
        part = job % S
        u = tl.arange(0, WIDTH)[None, :]
        if LEAF:
            index = part[:, None] * WIDTH + u
            valid = (row[:, None] < R) & (index < N)
            raw = tl.load(X + row[:, None] * N + index, mask=valid, other=0)
            original_keys = _topk_pack16(raw, index, valid, BITS, LARGEST)
        else:
            child = part[:, None] * FAN + u // K
            offset = (row[:, None] * CHILD_S + child) * K + u % K
            valid = (row[:, None] < R) & (u < FAN * K) & (child < CHILD_S)
            original_keys = tl.load(Child + offset, mask=valid, other=0)
        # Only this private bool tensor crosses a rank backedge. The int64
        # keys are immutable; masked_keys/win are local to the current rank.
        alive = original_keys != 0
        for rank in tl.range(0, K, num_stages=1, loop_unroll_factor=1):
            masked_keys = tl.where(alive, original_keys, 0)
            win = tl.max(masked_keys, axis=1)
            if ROOT:
                payload = (win & 65535).to(tl.uint16)
                original_index = ((1 << BITS) - 1) - ((win >> 16) & ((1 << BITS) - 1))
                dest = row * K + rank
                tl.store(V + dest, payload, mask=row < R)
                tl.store(I + dest, original_index, mask=row < R)
            else:
                tl.store(Next + job * K + rank, win, mask=row < R)
            alive = alive & (original_keys != win[:, None])


def _topk_round1_gate(x, k, dim):
    if (x.device.type != "cpu" or x.ndim == 0 or x.dtype != torch.float16
            or dim != x.ndim - 1 or not x.is_contiguous()):
        return False
    n = x.shape[-1]
    if not (256 <= n <= 1048576 and 1 <= k <= 32):
        return False
    bits = (n - 1).bit_length()
    rows = math.prod(x.shape[:-1])
    if rows == 0 or 16 + bits + 16 > 63:
        return False
    # Check signed-int64 byte addresses/allocation sizes before fast-path
    # allocations, including padded BM rows and the largest candidate layer.
    limit = (1 << 63) - 1
    segments = triton.cdiv(n, 256)
    return ((rows + 8) * n <= limit // 2
            and (rows + 8) * k <= limit // 8
            and (rows + 8) * segments * k <= limit // 8)


def _topk_round1(x, k, largest, rows, n):
    out_shape = (*x.shape[:-1], k)
    v = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    i = torch.empty(out_shape, dtype=torch.int64, device=x.device)
    xbits, vbits = x.view(torch.uint16), v.view(torch.uint16)
    bits = (n - 1).bit_length()
    segments = triton.cdiv(n, 256)
    # Child/Next are unused on LEAF/ROOT respectively; pass an existing int64
    # pointer for these static branches instead of allocating dummy workspaces.
    child = i
    child_segments = 0
    leaf = True
    with torch_device_fn.device(x.device):
        while True:
            root = segments == 1
            next_keys = i if root else torch.empty(
                (rows, segments, k), dtype=torch.int64, device=x.device)
            _topk_packed_level[(min(triton.cdiv(rows * segments, 8), 64),)](
                xbits, child, next_keys, vbits, i,
                rows, n, child_segments, segments, k, bits,
                LEAF=leaf, ROOT=root, LARGEST=bool(largest),
                BM=8, WIDTH=256, FAN=8, num_warps=4,
            )
            if root:
                break
            # K3 CPU launches finish synchronously before a parent reads Child.
            child = next_keys
            child_segments = segments
            segments = triton.cdiv(segments, 8)
            leaf = False
    return v, i


def topk(x, k, dim=-1, largest=True, sorted=True):
    """FP16 packed TopK with exact TK-BASE fallback; sorted=False may sort.

    Small k uses segment selection and eight-way merges. Large k uses the
    Designer's exact O(R*k*N) host-staged selection. No framework computation.
    """
    logger.debug("GEMS TOPK TK-BASE")
    k, dim = operator.index(k), operator.index(dim)
    ndim = max(x.ndim, 1)
    if not -ndim <= dim < ndim:
        raise IndexError("Dimension out of range")
    dim %= ndim
    assert dim == ndim - 1, "Currently only support topk in last dimension"
    n = x.shape[-1] if x.ndim else 1
    if not 0 <= k <= n:
        raise RuntimeError("selected index k out of range")
    if x.is_complex() or x.dtype == torch.bool:
        raise RuntimeError("topk is not implemented for complex or bool tensors")
    shape = tuple(x.shape[:-1]) if x.ndim else ()
    strides = tuple(x.stride()[:-1]) if x.ndim else ()
    axis_stride = x.stride(-1) if x.ndim else 0
    rows = math.prod(shape)
    if _topk_round1_gate(x, k, dim):
        return _topk_round1(x, k, largest, rows, n)
    # The scalar CPU API returns a scalar for either legal k (0 or 1).
    out_shape = (*shape, k) if x.ndim else ()
    v = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    i = torch.empty(out_shape, dtype=torch.int64, device=x.device)
    if (k == 0 and x.ndim) or rows == 0:
        return v, i
    count = k if x.ndim else 1
    bf16 = x.dtype == torch.bfloat16
    # Equal-itemsize dtype views preserve strides/storage offset, including
    # noncontiguous input. All selection and value movement remains in Triton.
    storage_dtype = torch.uint16 if bf16 else x.dtype
    kernel_x = x.view(torch.uint16) if bf16 else x
    kernel_v = v.view(torch.uint16) if bf16 else v
    floating = x.dtype.is_floating_point
    if floating:
        low, high = -float("inf"), float("inf")
    else:
        limits = torch.iinfo(x.dtype)
        low, high = limits.min, limits.max
    common = dict(LARGEST=bool(largest), FLOAT=floating, BF16=bf16, LOW=low, HIGH=high,
                  BM=8, BS=256, num_warps=4)
    with torch_device_fn.device(x.device):
        if count > 32:
            segments = triton.cdiv(n, 256)
            levels = [segments]
            while levels[-1] > 1:
                levels.append(triton.cdiv(levels[-1], 8))
            # Fixed O(R*S0) scratch: allocate once and reuse across all ranks.
            pv = torch.empty((2, rows * segments), dtype=storage_dtype, device=x.device)
            pi = torch.empty((2, rows * segments), dtype=torch.int64, device=x.device)
            po = torch.empty((2, rows * segments), dtype=torch.uint8, device=x.device)
            # Selecting a buffer is a metadata view, without copying values.
            buffers = ((pv[0], pi[0], po[0]), (pv[1], pi[1], po[1]))
            for rank in range(count):
                for level, parents in enumerate(levels):
                    children = levels[level - 1] if level else 0
                    cv, ci, co = buffers[(level - 1) % 2] if level else buffers[0]
                    nv, ni, no = buffers[level % 2]
                    # K3 CPU launches return after all programs complete. The
                    # next layer/rank starts only then; no asynchronous dispatch.
                    _large_k_one[(min(triton.cdiv(rows * parents, 8), 64),)](
                        kernel_x, kernel_v, i, cv, ci, co, nv, ni, no, rank,
                        rows, n, count, children, parents, axis_stride, shape, strides,
                        FIRST=(rank == 0), LEAF=(level == 0), ROOT=(parents == 1),
                        FAN=8, **common,
                    )
            return v, i
        segments = triton.cdiv(n, 256)
        if segments == 1:
            cv, ci = kernel_v, i
        else:
            cv = torch.empty((rows, segments, count), dtype=storage_dtype, device=x.device)
            ci = torch.empty((rows, segments, count), dtype=torch.int64, device=x.device)
        # K3 global flag buffers use bytes; alive/ok remain bool inside kernels.
        co = torch.empty((rows, segments, count), dtype=torch.uint8, device=x.device)
        _segments[(min(triton.cdiv(rows * segments, 8), 64),)](
            kernel_x, cv, ci, co, rows, n, segments, count, axis_stride, shape, strides, **common,
        )
        while segments > 1:
            parents = triton.cdiv(segments, 8)
            if parents == 1:
                nv, ni = kernel_v, i
            else:
                nv = torch.empty((rows, parents, count), dtype=storage_dtype, device=x.device)
                ni = torch.empty((rows, parents, count), dtype=torch.int64, device=x.device)
            no = torch.empty((rows, parents, count), dtype=torch.uint8, device=x.device)
            _merge[(min(triton.cdiv(rows * parents, 8), 64),)](
                cv, ci, co, nv, ni, no, rows, segments, parents, count, FAN=8, **common,
            )
            cv, ci, co, segments = nv, ni, no, parents
    return v, i
