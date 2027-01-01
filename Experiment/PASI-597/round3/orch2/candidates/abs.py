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



# Candidate r1_o0_abs; plan P597-R1-ABS-O0-FLAT.
@triton.jit
def _abs_cuda_flat_kernel(A, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    values = tl.load(A + offsets, mask=mask, other=0, cache_modifier=".ca")
    tl.store(Out + offsets, tl.abs(values), mask=mask, cache_modifier=".wb")


# Candidate r3_o2_abs; plan P597-R3-ABS-O2-PACKED64.
@triton.jit
def _abs_cuda_packed64_kernel(
    A, Out, N_WORDS: tl.constexpr, BLOCK_WORDS: tl.constexpr
):
    # Reinterpret each pair of FP32 values; do not convert their numeric values.
    a_words = A.to(tl.pointer_type(tl.uint64))
    out_words = Out.to(tl.pointer_type(tl.uint64))
    words = tl.program_id(0) * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    mask = words < N_WORDS
    values = tl.load(a_words + words, mask=mask, other=0, cache_modifier=".ca")
    positive = values & 0x7FFFFFFF7FFFFFFF
    tl.store(out_words + words, positive, mask=mask, cache_modifier=".wb")


def _use_cuda_flat(A):
    # Only metadata participates in dispatch; every launch reads current input.
    return (
        A.is_cuda
        and A.dtype == torch.float32
        and tuple(A.shape) == (1024, 1024)
        and A.is_contiguous()
        and not A.is_conj()
        and not A.is_neg()
        and torch.cuda.get_device_capability(A.device) == (8, 0)
    )


def _launch_cuda_flat(A, out):
    # _use_cuda_flat has already established the fixed dense FP32 target.
    # Storage-offset views can be contiguous but only 4-byte aligned.
    packed = (
        A.numel() % 2 == 0
        and A.data_ptr() % 8 == 0
        and out.data_ptr() % 8 == 0
    )
    with torch_device_fn.device(A.device):
        if packed:
            _abs_cuda_packed64_kernel[(1024,)](
                A, out, A.numel() // 2,
                BLOCK_WORDS=512, num_warps=4, num_stages=1,
            )
        else:
            _abs_cuda_flat_kernel[(1024,)](
                A, out, A.numel(), BLOCK=1024, num_warps=4, num_stages=1
            )


def abs(A):
    logger.debug("GEMS ABS")
    if _use_cuda_flat(A):
        out = torch.empty_like(A)
        _launch_cuda_flat(A, out)
        return out
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    if _use_cuda_flat(A):
        _launch_cuda_flat(A, A)
        return A
    abs_func(A, out0=A)
    return A
