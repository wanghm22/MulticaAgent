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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mv"),
    key=["M", "N"],
    strategy=["align32", "align32"],
    flagtune_op_name="mv",
)
@triton.jit
def mv_kernel(
    A,
    B,
    C,
    N,
    M,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = ext.program_id(0)
    offset_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    offset_m = tl.arange(0, BLOCK_M)[None, :]
    n_mask = offset_n < N
    A_ptrs = A + offset_n * stride_an + offset_m * stride_am
    B_ptrs = B + offset_m * stride_bm
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for m in range(0, M, BLOCK_M):
        m_mask = m + offset_m < M
        a = tl.load(A_ptrs, mask=n_mask & m_mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        acc += a * b
        A_ptrs += BLOCK_M * stride_am
        B_ptrs += BLOCK_M * stride_bm

    acc = tl.sum(acc, axis=1)
    C_ptrs = C + offset_n * stride_cn
    tl.store(C_ptrs, acc[:, None], mask=n_mask)


@triton.jit
def _r1_o2_mv_ilp4_kernel(
    A, V, Out,
    ROWS: tl.constexpr, K: tl.constexpr, K_TILE: tl.constexpr,
):
    # P597-R1-MV-O2-ILP4: one vec load feeds four independent fp32 chains.
    row = tl.program_id(0) * 4
    lanes = tl.arange(0, K_TILE)
    acc0 = tl.zeros((K_TILE,), dtype=tl.float32)
    acc1 = tl.zeros((K_TILE,), dtype=tl.float32)
    acc2 = tl.zeros((K_TILE,), dtype=tl.float32)
    acc3 = tl.zeros((K_TILE,), dtype=tl.float32)
    for start in tl.static_range(0, K, K_TILE):
        ks = start + lanes
        v = tl.load(V + ks, mask=ks < K, other=0.0).to(tl.float32)
        a0 = tl.load(A + row * K + ks,
                     mask=(row < ROWS) & (ks < K), other=0.0).to(tl.float32)
        a1 = tl.load(A + (row + 1) * K + ks,
                     mask=(row + 1 < ROWS) & (ks < K), other=0.0).to(tl.float32)
        a2 = tl.load(A + (row + 2) * K + ks,
                     mask=(row + 2 < ROWS) & (ks < K), other=0.0).to(tl.float32)
        a3 = tl.load(A + (row + 3) * K + ks,
                     mask=(row + 3 < ROWS) & (ks < K), other=0.0).to(tl.float32)
        acc0 = tl.fma(a0, v, acc0)
        acc1 = tl.fma(a1, v, acc1)
        acc2 = tl.fma(a2, v, acc2)
        acc3 = tl.fma(a3, v, acc3)
    sum0 = tl.sum(acc0, axis=0)
    sum1 = tl.sum(acc1, axis=0)
    sum2 = tl.sum(acc2, axis=0)
    sum3 = tl.sum(acc3, axis=0)
    output_lanes = tl.arange(0, 4)
    sums = tl.where(output_lanes == 0, sum0,
                    tl.where(output_lanes == 1, sum1,
                             tl.where(output_lanes == 2, sum2, sum3)))
    tl.store(Out + row + output_lanes, sums.to(Out.dtype.element_ty),
             mask=row + output_lanes < ROWS)


def _r1_o2_mv_ilp4_scenario(inp, vec, out):
    return (
        tuple(inp.shape) == (160, 1024) and tuple(vec.shape) == (1024,)
        and tuple(out.shape) == (160,)
        and inp.is_cuda and vec.is_cuda and out.is_cuda
        and inp.device == vec.device == out.device
        and inp.dtype == vec.dtype == out.dtype == torch.float16
        and inp.is_contiguous() and vec.is_contiguous() and out.is_contiguous()
        and torch.cuda.get_device_capability(inp.device) == (8, 0)
    )


def mv(inp, vec):
    logger.debug("GEMS MV")
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    if _r1_o2_mv_ilp4_scenario(inp, vec, out):
        with torch_device_fn.device(inp.device):
            _r1_o2_mv_ilp4_kernel[(40,)](
                inp, vec, out, ROWS=N, K=M, K_TILE=256,
                num_warps=4, num_stages=1,
            )
        return out
    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)
    with torch_device_fn.device(inp.device):
        mv_kernel[grid](
            inp,
            vec,
            out,
            N,
            M,
            inp.stride(0),
            inp.stride(1),
            vec.stride(0),
            out.stride(0),
        )
    return out
