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
def _abs_output_band_kernel(A, Out, N, D, R: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns one 2 MiB virtual-address band of this fresh output.
    # Clipping keeps the first/last bands inside the actual tensor storage.
    pid = tl.program_id(0)
    lo = tl.maximum(0, pid * R - D)
    hi = tl.minimum(N, (pid + 1) * R - D)
    lanes = tl.arange(0, BLOCK)
    for start in range(lo, hi, BLOCK):
        offsets = start + lanes
        mask = offsets < hi
        values = tl.load(A + offsets, mask=mask, other=0.0)
        tl.store(Out + offsets, tl.abs(values), mask=mask)


def abs(A):
    logger.debug("GEMS ABS")
    if (
        A.device.type == "cpu"
        and A.dtype == torch.float32
        and A.is_contiguous()
        and not A.requires_grad
        and 0 < A.numel() <= 1048576
    ):
        # Do not pre-touch or reuse this allocation: first writes belong to
        # the program selected by the virtual output address below.
        out = torch.empty_like(A, memory_format=torch.contiguous_format)
        ptr = out.data_ptr()
        if ptr % 4 == 0:
            n = A.numel()
            span = 2097152
            elements_per_band = span // 4
            d = (ptr % span) // 4
            grid = (d + n + elements_per_band - 1) // elements_per_band
            _abs_output_band_kernel[(grid,)](
                A, out, n, d, R=elements_per_band, BLOCK=1024, num_warps=4
            )
            return out
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    abs_func(A, out0=A)
    return A
