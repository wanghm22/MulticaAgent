"""CPU library absolute value with the original native CPU input contract."""

import torch

from . import check_inputs


def abs(x):
    check_inputs(x)
    return torch.abs(x)
