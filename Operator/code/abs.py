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
def _abs_direct512_kernel(A, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(A + offsets, mask=offsets < N, other=0.0)
    tl.store(Out + offsets, tl.abs(values), mask=offsets < N)


def abs(A):
    logger.debug("GEMS ABS")
    # The installed pointwise_dynamic cannot compile CUDA complex pointers.
    # Preserve complex-to-real semantics with the native CUDA fallback.
    if A.is_cuda and A.dtype in (torch.complex64, torch.complex128):
        return torch.abs(A)
    # r1.o0.abs.direct512: specialize only metadata; retain generic promotion.
    if (A.is_cuda and A.dtype == torch.float32
            and A.shape == (1024, 1024) and A.is_contiguous()):
        out = torch.empty_like(A)
        with torch.cuda.device(A.device):
            _abs_direct512_kernel[(2048,)](
                A, out, 1048576, BLOCK=512, num_warps=4, num_stages=1
            )
        return out
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    abs_func(A, out0=A)
    return A