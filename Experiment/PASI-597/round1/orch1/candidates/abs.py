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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
@triton.jit
def abs_func(x):
    return tl.abs(x)


@triton.jit
def _abs_persistent_kernel(
    inp, out, numel: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr
):
    lanes = tl.arange(0, BLOCK)
    for start in tl.range(tl.program_id(0) * BLOCK, numel, GRID * BLOCK):
        offsets = start + lanes
        valid = offsets < numel
        x = tl.load(inp + offsets, mask=valid, other=0.0, cache_modifier=".ca")
        tl.store(out + offsets, tl.abs(x), mask=valid, cache_modifier=".wb")


def _use_persistent_abs(A):
    return (
        isinstance(A, torch.Tensor)
        and A.is_cuda
        and torch.version.cuda is not None
        and A.dtype == torch.float32
        and A.layout == torch.strided
        and A.shape == (1024, 1024)
        and A.is_contiguous()
        and not A.is_neg()
        and not A.requires_grad
        and torch.cuda.get_device_capability(A.device) == (8, 0)
    )


def _persistent_abs(A, out):
    # Two CTAs per A100 SM. Each tile is assigned to tile_id % grid.
    block = 1024
    grid = min(triton.cdiv(A.numel(), block), 2 * 108)
    with torch.cuda.device(A.device):
        _abs_persistent_kernel[(grid,)](
            A, out, A.numel(), BLOCK=block, GRID=grid, num_warps=4, num_stages=1
        )
    return out


def abs(A):
    logger.debug("GEMS ABS")
    if _use_persistent_abs(A):
        return _persistent_abs(A, torch.empty_like(A))
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    if _use_persistent_abs(A):
        return _persistent_abs(A, A)
    abs_func(A, out0=A)
    return A
