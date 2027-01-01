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


# PASI-597 / P597-R1-MV-O0-ROW: one complete row per CTA.
@libentry()
@triton.jit
def _mv_o0_row_kernel(A, B, C, N: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    HALF: tl.constexpr = BLOCK // 2
    j = tl.arange(0, HALF)
    k = j + HALF
    a_row = A + row * M
    a0 = tl.load(a_row + j, mask=(row < N) & (j < M), other=0.0).to(tl.float32)
    a1 = tl.load(a_row + k, mask=(row < N) & (k < M), other=0.0).to(tl.float32)
    b0 = tl.load(B + j, mask=j < M, other=0.0).to(tl.float32)
    b1 = tl.load(B + k, mask=k < M, other=0.0).to(tl.float32)
    paired = tl.fma(a0, b0, a1 * b1)
    total = tl.sum(paired, axis=0)
    tl.store(C + row, total.to(C.dtype.element_ty), mask=row < N)


def _mv_o0_row_scenario(inp, vec):
    return (
        inp.is_cuda and vec.is_cuda
        and inp.device == vec.device
        and not (inp.is_neg() or inp.is_conj() or vec.is_neg() or vec.is_conj())
        and tuple(inp.shape) == (160, 1024)
        and tuple(vec.shape) == (1024,)
        and inp.dtype == vec.dtype == torch.float16
        and inp.is_contiguous() and vec.is_contiguous()
        and torch.cuda.get_device_capability(inp.device) == (8, 0)
    )


def mv(inp, vec):
    logger.debug("GEMS MV")
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    if _mv_o0_row_scenario(inp, vec):
        with torch_device_fn.device(inp.device):
            _mv_o0_row_kernel[(160,)](
                inp, vec, out, N=160, M=1024, BLOCK=1024,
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