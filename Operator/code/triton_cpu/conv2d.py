"""CPU library NCHW convolution with per-call FP32 arithmetic."""

import torch

from . import check_inputs


def _pair(value):
    return (value, value) if isinstance(value, int) else value


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    check_inputs(x, weight)
    batch, c, h, w = x.shape
    out_channels, wc, kh, kw = weight.shape
    if c != wc or groups != 1:
        raise ValueError("Expected OIHW weights matching all input channels and groups=1")
    if bias is not None:
        check_inputs(x, bias)
        if bias.shape != (out_channels,):
            raise ValueError("Expected one bias per output channel")
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    if min(sh, sw, dh, dw) <= 0 or min(ph, pw) < 0:
        raise ValueError("Invalid stride, dilation or padding")
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if min(oh, ow) <= 0 or batch * out_channels * oh * ow >= 2**31:
        raise ValueError("Invalid output size")
    y = torch.conv2d(
        x.float(), weight.float(), None if bias is None else bias.float(),
        (sh, sw), (ph, pw), (dh, dw), groups=1,
    )
    return y.to(x.dtype).contiguous()
