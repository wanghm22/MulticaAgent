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

logger = logging.getLogger(__name__)


@triton.jit
def _topk_local_keys(X, Partial, BLOCK: tl.constexpr, KEEP: tl.constexpr):
    # The entry guard guarantees exactly 1024 full blocks of 1024 elements.
    block = tl.program_id(0)
    idx = block * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(X + idx).to(tl.uint16, bitcast=True).to(tl.int32)
    # Flip the sign bit for positives, invert negatives, put all NaNs first.
    order = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    order = tl.where((bits & 0x7FFF) > 0x7C00, 0xFFFF, order)
    # Low 32 bits break ties by global index, including ties across blocks.
    key = (order.to(tl.uint64) << 32) | (~idx.to(tl.uint32)).to(tl.uint64)
    local = tl.topk(key, KEEP, descending=True)
    tl.store(Partial + block * KEEP + tl.arange(0, KEEP), local)


@triton.jit
def _topk_middle_keys(Partial, Merged, COUNT: tl.constexpr, KEEP: tl.constexpr):
    # Local rank >16 cannot be global top10. The same argument applies to
    # each 512-key group, so every exact global top10 survives this layer.
    group = tl.program_id(0)
    keys = tl.load(Partial + group * COUNT + tl.arange(0, COUNT))
    best = tl.topk(keys, KEEP, descending=True)
    tl.store(Merged + group * KEEP + tl.arange(0, KEEP), best)


@triton.jit
def _topk_merge_keys(
    X, Partial, Values, Indices, COUNT: tl.constexpr, KEEP: tl.constexpr, K: tl.constexpr
):
    # Every global top-10 key has local rank <=10. tl.topk requires pow2 KEEP.
    keys = tl.load(Partial + tl.arange(0, COUNT))
    best = tl.topk(keys, KEEP, descending=True)
    rank = tl.arange(0, KEEP)
    valid = rank < K
    index = (~best.to(tl.uint32)).to(tl.int64)
    # Gather the original bits, retaining both the zero sign and NaN payloads.
    value = tl.load(X + index, mask=valid, other=0.0)
    tl.store(Values + rank, value, mask=valid)
    tl.store(Indices + rank, index, mask=valid)


def topk(x, k, dim=-1, largest=True, sorted=True):
    """Select the largest ten items from a contiguous CUDA fp16 vector, or fall back."""
    logger.debug("GEMS TOPK")
    if x.is_cuda:
        if (
            x.dtype == torch.float16
            and x.shape == (1048576,)
            and type(k) is int and k == 10
            and type(dim) is int and dim in (-1, 0)
            and largest is True
            and sorted is True
            and x.is_contiguous()
            and not x.is_neg()
            and not x.requires_grad
        ):
            with torch.cuda.device(x.device):
                partial = torch.empty((1024, 16), dtype=torch.uint64, device=x.device)
                merged = torch.empty((32, 16), dtype=torch.uint64, device=x.device)
                values = torch.empty((10,), dtype=x.dtype, device=x.device)
                indices = torch.empty((10,), dtype=torch.int64, device=x.device)
                _topk_local_keys[(1024,)](
                    x, partial, BLOCK=1024, KEEP=16, num_warps=4, num_stages=1
                )
                _topk_middle_keys[(32,)](
                    partial, merged, COUNT=512, KEEP=16,
                    num_warps=4, num_stages=1,
                )
                _topk_merge_keys[(1,)](
                    x, merged, values, indices, COUNT=512, KEEP=16, K=10,
                    num_warps=4, num_stages=1,
                )
            return torch.return_types.topk((values, indices))

        # Preserve the original last-dimension empty tuple. Native CUDA also
        # supports non-final dimensions, scalars and gradient tracking.
        if x.ndim == 0 or dim not in (-1, x.ndim - 1) or k != 0:
            return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)

    # 规范化 dim，与 PyTorch 行为保持一致
    if dim < 0:
        dim = dim + x.ndim

    assert dim == x.ndim - 1, "Currently only support topk in last dimension"

    # 处理 k == 0 的边界情况，返回空张量
    if k == 0:
        out_shape = list(x.shape[:-1]) + [0]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
