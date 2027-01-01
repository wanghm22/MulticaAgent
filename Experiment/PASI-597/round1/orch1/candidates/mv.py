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
def _mv_splitk_partial_kernel(A, Vec, Partial):
    split = tl.program_id(1)
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = split * 256 + tl.arange(0, 256)
    a = tl.load(
        A + rows[:, None] * 1024 + k[None, :],
        mask=(rows[:, None] < 160) & (k[None, :] < 1024),
        other=0.0,
    ).to(tl.float32)
    vec = tl.load(Vec + k, mask=k < 1024, other=0.0).to(tl.float32)
    sums = tl.sum(a * vec[None, :], axis=1)
    tl.store(Partial + split * 160 + rows, sums, mask=rows < 160)


@triton.jit
def _mv_splitk_merge_kernel(Partial, Out):
    rows = tl.arange(0, 256)
    valid = rows < 160
    acc = tl.load(Partial + rows, mask=valid, other=0.0)
    for split in tl.static_range(1, 4):
        acc += tl.load(Partial + split * 160 + rows, mask=valid, other=0.0)
    tl.store(Out + rows, acc.to(tl.float16), mask=valid)


def mv(inp, vec):
    logger.debug("GEMS MV")
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"
    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)
    with torch_device_fn.device(inp.device):
        if (
            inp.is_cuda
            and inp.device == vec.device
            and inp.dtype == vec.dtype == torch.float16
            and inp.shape == (160, 1024)
            and vec.shape == (1024,)
            and inp.is_contiguous()
            and vec.is_contiguous()
            and not inp.is_neg()
            and not vec.is_neg()
            and torch.cuda.get_device_capability(inp.device) == (8, 0)
        ):
            partial = torch.empty((4, 160), device=inp.device, dtype=torch.float32)
            _mv_splitk_partial_kernel[(40, 4)](
                inp, vec, partial, num_warps=4, num_stages=1
            )
            _mv_splitk_merge_kernel[(1,)](partial, out, num_warps=4, num_stages=1)
            return out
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