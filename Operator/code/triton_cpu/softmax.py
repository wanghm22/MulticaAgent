"""Adapted from triton-cpu v3.8.0, python/tutorials/cpu/02-fused-softmax.py."""

import torch
import triton
import triton.language as tl

from . import check_inputs


@triton.jit
def _softmax_cpu(x, out, width: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * width + col
    row = tl.load(x + offset, mask=col < width, other=-float("inf")).to(tl.float32)
    numerator = tl.exp(row - tl.max(row, axis=0))
    tl.store(out + offset, numerator / tl.sum(numerator, axis=0), mask=col < width)


def softmax(x, dim=-1):
    check_inputs(x)
    if x.ndim == 0 or dim not in (-1, x.ndim - 1) or x.size(-1) > 4096:
        raise ValueError("Expected last-axis softmax with width <= 4096")
    if x.dtype == torch.float16:
        return torch.softmax(x, dim=dim)
    out = torch.empty_like(x)
    width = x.size(-1)
    _softmax_cpu[(x.numel() // width,)](x, out, width, triton.next_power_of_2(width))
    return out
