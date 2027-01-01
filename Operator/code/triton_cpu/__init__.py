"""Forward kernels for the local CPU benchmarks. See CPU.md for supported inputs."""

import torch
import triton

if triton.knobs.runtime.interpret:
    raise RuntimeError("Disable TRITON_INTERPRET to benchmark compiled CPU kernels")
if "cpu" not in triton.backends.backends:
    raise RuntimeError("Install the triton-lang/triton-cpu wheel from requirements-cpu.txt")
triton.runtime.driver.set_active_to_cpu()


def check_inputs(*tensors):
    for t in tensors:
        if t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("Expected a contiguous CPU tensor")
        if t.dtype not in (torch.float16, torch.float32) or t.dtype != tensors[0].dtype:
            raise TypeError("Inputs must have matching float16 or float32 dtypes")
        if t.numel() == 0 or t.numel() >= 2**31:
            raise ValueError("Expected nonempty inputs with int32 offsets")
