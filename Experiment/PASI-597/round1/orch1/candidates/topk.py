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
def _topk_local_sort_kernel(
    X,
    Scratch,
    LENGTH: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = block * BLOCK + lane
    valid = idx < LENGTH
    x = tl.load(X + idx, mask=valid, other=0.0)
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    magnitude = bits & 0x7FFF
    # Monotone fp16 order, with signed zeros tied and all NaNs above +inf.
    value_key = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    value_key = tl.where(magnitude == 0, 0x8000, value_key)
    value_key = tl.where(magnitude > 0x7C00, 0xFFFF, value_key)
    # Bit 48 marks a real item. Smaller indices win ties across all CTAs.
    tie_key = 0xFFFFFFFF - idx.to(tl.int64)
    packed = (1 << 48) | (value_key.to(tl.int64) << 32) | tie_key
    keys = tl.where(valid, packed, 0)
    ordered = tl.sort(keys, descending=True)
    # A global top-10 item has at most nine predecessors in its own block.
    tl.store(Scratch + block * KEEP + lane, ordered, mask=lane < KEEP)


@triton.jit
def _topk_merge_sort_kernel(
    X,
    Scratch,
    Values,
    Indices,
    LENGTH: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    # The first pass writes exactly 256 * 16 == BLOCK packed keys.
    keys = tl.load(Scratch + lane, mask=lane < BLOCK, other=0)
    ordered = tl.sort(keys, descending=True)
    idx = 0xFFFFFFFF - (ordered & 0xFFFFFFFF)
    selected = (lane < K) & (idx < LENGTH)
    # Gather directly to preserve signed zeros and the original NaN payloads.
    values = tl.load(X + idx, mask=selected, other=0.0)
    tl.store(Values + lane, values, mask=selected)
    tl.store(Indices + lane, idx, mask=selected)


def topk(x, k, dim=-1, largest=True, sorted=True):
    """
    SM80 上对连续的 1M 元素 fp16 输入用两级排序选取最大 10 项。
    其他情况（包括 K3 和需要梯度时）保留原生 torch.topk 路径。

    参数与返回值与 torch.topk 一致：
      - x:        输入张量
      - k:        保留的元素个数
      - dim:      沿哪个维度取 topk，默认 -1
      - largest:  True 取最大，False 取最小
      - sorted:   是否对结果排序
    返回 (values, indices) 元组。
    """
    logger.debug("GEMS TOPK")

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

    if (
        x.is_cuda
        and x.shape == (1048576,)
        and x.dtype == torch.float16
        and x.is_contiguous()
        and not x.is_neg()
        and not x.requires_grad
        and dim == 0
        and isinstance(k, int)
        and k == 10
        and largest is True
        and isinstance(sorted, bool)
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    ):
        with torch.cuda.device(x.device):
            scratch = torch.empty((256, 16), dtype=torch.int64, device=x.device)
            values = torch.empty((k,), dtype=x.dtype, device=x.device)
            indices = torch.empty((k,), dtype=torch.int64, device=x.device)
            _topk_local_sort_kernel[(256,)](
                x, scratch, LENGTH=x.numel(), BLOCK=4096, KEEP=16, num_warps=8
            )
            _topk_merge_sort_kernel[(1,)](
                x, scratch, values, indices,
                LENGTH=x.numel(), BLOCK=scratch.numel(), K=k, num_warps=8,
            )
        return torch.return_types.topk((values, indices))

    return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)
