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
def _mv_round1(A, X, Y, R, K, SA0, SA1, SX, SY,
               BM: tl.constexpr, BK: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(R, BM), tl.num_programs(0)):
        rows = tile.to(tl.int64) * BM + tl.arange(0, BM)
        lanes = tl.arange(0, BK)
        acc = tl.zeros((BM, BK), tl.float32)
        for start in range(0, K, BK):
            cols = start.to(tl.int64) + lanes
            a = tl.load(A + rows[:, None] * SA0 + cols[None, :] * SA1,
                        mask=(rows[:, None] < R) & (cols[None, :] < K), other=0).to(tl.float32)
            x = tl.load(X + cols * SX, mask=cols < K, other=0).to(tl.float32)
            acc = tl.fma(a, x[None, :], acc)
        value = tl.sum(acc, axis=1)
        tl.store(Y + rows * SY, value, mask=rows < R)


def mv(inp, vec):
    logger.debug("GEMS MV")
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    if (inp.device.type == "cpu" and inp.dtype == vec.dtype
            and inp.dtype in (torch.float16, torch.float32)):
        if N:
            with torch_device_fn.device(inp.device):
                _mv_round1[(min(triton.cdiv(N, 8), 64),)](
                    inp, vec, out, N, M, inp.stride(0), inp.stride(1),
                    vec.stride(0), out.stride(0), BM=8, BK=128, num_warps=4,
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