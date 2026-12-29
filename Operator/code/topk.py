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

# Candidate r2_o2_topk_v2; plan R2-TOPK-02; parent r1_o2_topk_v1.
# Parent SHA256: c8ed9db348d54b32d7fd14609404a7c3281abc855a6f035bf820beae3f2c95f6
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _topk_local_keys(
    X,
    PartialKeys,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    SLOTS: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, mask=offsets < N, other=0.0).to(tl.float32)
    bits = values.to(tl.uint32, bitcast=True)
    # Numerical ties between +0 and -0 use only the original input index.
    bits = tl.where(values == 0.0, 0, bits).to(tl.uint32)
    numeric_code = tl.where(
        (bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000
    ).to(tl.uint32)
    max_u32 = tl.full((), 0xffffffff, tl.uint32)
    code = tl.where(values != values, max_u32, numeric_code).to(tl.uint32)
    # Cast before shifting: the high word is the sortable numerical code,
    # the low word makes smaller original indices larger keys, even for NaNs.
    keys = (code.to(tl.uint64) << 32) | (
        max_u32 - offsets.to(tl.uint32)
    ).to(tl.uint64)
    zero = tl.full((), 0, tl.uint64)
    keys = tl.where(offsets < N, keys, zero)
    slots = tl.arange(0, SLOTS)
    tl.store(PartialKeys + pid * SLOTS + slots, zero, mask=slots >= K)
    for rank in range(K):
        best_key = tl.max(keys, axis=0)
        tl.store(PartialKeys + pid * SLOTS + rank, best_key)
        # Original indices make valid keys unique. Invalid zero never wins
        # while ten valid entries remain, including when every value is -inf.
        keys = tl.where(keys == best_key, zero, keys)


@triton.jit
def _topk_merge_keys(
    X,
    PartialKeys,
    OutputValues,
    OutputIndices,
    POOL: tl.constexpr,
    K: tl.constexpr,
):
    slots = tl.arange(0, POOL)
    keys = tl.load(PartialKeys + slots)
    max_u32 = tl.full((), 0xffffffff, tl.uint32)
    zero = tl.full((), 0, tl.uint64)
    for rank in range(K):
        best_key = tl.max(keys, axis=0)
        original_index = (max_u32 - best_key.to(tl.uint32)).to(tl.int64)
        # Gather the original fp16 datum so signed zero and NaN payloads do
        # not need to be reconstructed from the canonical sorting code.
        original_value = tl.load(X + original_index)
        tl.store(OutputValues + rank, original_value)
        tl.store(OutputIndices + rank, original_index)
        keys = tl.where(keys == best_key, zero, keys)


def _topk_triton_exact(x):
    # Per-call scratch and outputs; the 512-by-2048 / 8192-pool topology is
    # unchanged. One uint64 key replaces each (fp32 value, int32 index) pair.
    partial_keys = torch.empty((512, 16), device=x.device, dtype=torch.uint64)
    values = torch.empty((10,), device=x.device, dtype=x.dtype)
    indices = torch.empty((10,), device=x.device, dtype=torch.int64)
    with torch.cuda.device(x.device):
        _topk_local_keys[(512,)](
            x, partial_keys,
            N=1048576, BLOCK=2048, K=10, SLOTS=16, num_warps=4,
        )
        _topk_merge_keys[(1,)](
            x, partial_keys, values, indices,
            POOL=8192, K=10, num_warps=8,
        )
    return torch.return_types.topk((values, indices))


def topk(x, k, dim=-1, largest=True, sorted=True):
    """Last-dimension topk, with exact local/merge CUDA selection.

    The optimized path uses one total order in both stages: valid entries
    first, NaNs before numbers, descending numerical value, then increasing
    original index.  Taking ten entries from each disjoint block preserves
    the global top ten under this order.  Inputs requiring gradients retain
    torch.topk's autograd path, as do all other unsupported metadata.
    """
    logger.debug("GEMS TOPK (exact Triton CUDA selection with torch fallback)")

    if dim < 0:
        dim = dim + x.ndim

    assert dim == x.ndim - 1, "Currently only support topk in last dimension"

    if k == 0:
        out_shape = list(x.shape[:-1]) + [0]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    if (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 1
        and x.numel() == 1048576
        and x.is_contiguous()
        and not x.requires_grad
        and dim == 0
        and k == 10
        and largest is True
        and sorted is True
    ):
        return _topk_triton_exact(x)

    return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
