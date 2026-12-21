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
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
@triton.jit
def abs_func(x):
    return tl.abs(x)


@triton.jit
def _abs_scalar_or_complex(
    Real, Imag, Out, N,
    SHAPE: tl.constexpr, SX: tl.constexpr, SY: tl.constexpr,
    COMPLEX: tl.constexpr, BLOCK: tl.constexpr,
):
    # Vector pointers also for a scalar: K3 does not lower scalar memory ops.
    for tile in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
        linear = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        rest = linear
        ix = tl.full((BLOCK,), 0, tl.int64)
        iy = tl.full((BLOCK,), 0, tl.int64)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            coord = rest % SHAPE[d]
            rest = rest // SHAPE[d]
            ix += coord * SX[d]
            iy += coord * SY[d]
        a = tl.abs(tl.load(Real + ix, mask=linear < N, other=0))
        if COMPLEX:
            b = tl.abs(tl.load(Imag + ix, mask=linear < N, other=0))
            if a.dtype != tl.float64:
                a = a.to(tl.float32)
                b = b.to(tl.float32)
            hi = tl.maximum(a, b)
            lo = tl.minimum(a, b)
            ratio = lo / tl.where(hi > 0, hi, 1.0)
            value = hi * tl.sqrt(1.0 + ratio * ratio)
            value = tl.where(hi == 0, 0.0, value)
            value = tl.where((a != a) | (b != b), float("nan"), value)
            # hypot(inf, nan) is inf; infinity takes precedence over NaN.
            value = tl.where((a == float("inf")) | (b == float("inf")),
                             float("inf"), value)
        else:
            value = a
        tl.store(Out + iy, value, mask=linear < N)


def _special_abs(A, out=None):
    is_complex = A.is_complex()
    real = A.real if is_complex else A
    imag = A.imag if is_complex else real
    if out is None:
        out = torch.empty_like(real)
    n = A.numel()
    if n:
        with torch_device_fn.device(A.device):
            _abs_scalar_or_complex[(min(triton.cdiv(n, 256), 64),)](
                real, imag, out, n, tuple(A.shape), tuple(real.stride()),
                tuple(out.stride()), is_complex, 256, num_warps=4,
            )
    return out



@triton.jit
def _abs_round1(X, Y, N, BX: tl.constexpr):
    # CPU program owners cover every logical vector tile, including tails.
    for tile in range(tl.program_id(0), tl.cdiv(N, BX), tl.num_programs(0)):
        i = tile.to(tl.int64) * BX + tl.arange(0, BX)
        x = tl.load(X + i, mask=i < N, other=0)
        tl.store(Y + i, tl.abs(x), mask=i < N)


def _abs_round1_gate(A):
    return (A.device.type == "cpu" and A.ndim > 0 and A.is_contiguous()
            and A.dtype in (torch.float16, torch.float32,
                            torch.float64, torch.int8, torch.int16,
                            torch.int32, torch.int64))


def _abs_round1_run(A, out=None):
    if out is None:
        out = torch.empty_like(A)
    n = A.numel()
    if n:
        with torch_device_fn.device(A.device):
            _abs_round1[(min(triton.cdiv(n, 1024), 64),)](
                A, out, n, BX=1024, num_warps=4,
            )
    return out


def abs(A):
    logger.debug("GEMS ABS")
    if A.ndim == 0 or A.is_complex():
        return _special_abs(A)
    if _abs_round1_gate(A):
        return _abs_round1_run(A)
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS ABS_")
    if A.is_complex():
        raise RuntimeError("In-place abs is not supported for complex tensors")
    if A.ndim == 0:
        return _special_abs(A, out=A)
    if _abs_round1_gate(A):
        return _abs_round1_run(A, out=A)
    abs_func(A, out0=A)
    return A
