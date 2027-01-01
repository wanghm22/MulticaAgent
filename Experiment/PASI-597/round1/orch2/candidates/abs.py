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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
@triton.jit
def abs_func(x):
    return tl.abs(x)


@triton.jit
def _abs_cuda_cache_kernel(A, O, N: tl.constexpr, BLOCK: tl.constexpr):
    # P597-R1-ABS-O2-CACHE: keep the O0 flat geometry, change only load policy.
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(A + offsets, mask=offsets < N, other=0.0, cache_modifier=".cg")
    tl.store(O + offsets, tl.abs(values), mask=offsets < N, cache_modifier=".wb")


def _use_cuda_cache_kernel(A):
    return (
        A.is_cuda
        and A.dtype == torch.float32
        and tuple(A.shape) == (1024, 1024)
        and A.is_contiguous()
        and torch.cuda.get_device_capability(A.device) == (8, 0)
    )


def abs(A):
    logger.debug("GEMS ABS")
    if _use_cuda_cache_kernel(A):
        out = torch.empty_like(A)
        with torch_device_fn.device(A.device):
            _abs_cuda_cache_kernel[(1024,)](
                A, out, A.numel(), BLOCK=1024, num_warps=4, num_stages=1
            )
        return out
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    if _use_cuda_cache_kernel(A):
        with torch_device_fn.device(A.device):
            _abs_cuda_cache_kernel[(1024,)](
                A, A, A.numel(), BLOCK=1024, num_warps=4, num_stages=1
            )
        return A
    abs_func(A, out0=A)
    return A
