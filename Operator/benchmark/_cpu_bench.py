"""Shared setup and wall-clock timing for the CPU benchmark scripts."""

import csv
import importlib
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import triton

# Import the CPU package directly. 'code' is also a Python standard library module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def load_op(name):
    if not __debug__:
        raise RuntimeError("Run without python -O so that accuracy checks are enabled")
    module = importlib.import_module(f"triton_cpu.{name}")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "cpu" or triton.knobs.runtime.interpret:
        raise RuntimeError("Expected native Triton CPU JIT")
    torch.manual_seed(0)
    print(f"{name} | torch={torch.__version__} cuda={torch.version.cuda} "
          f"triton={version('triton')} target={target.backend}/{target.arch} seed=0")
    print(f"PID={os.getpid()}  CPU affinity={sorted(os.sched_getaffinity(0))}  "
          f"OMP_NUM_THREADS={os.getenv('OMP_NUM_THREADS', 'default')}")
    return getattr(module, name)


def measure(fn, *, op, dtype, max_abs_err, bytes_moved, flops=None):
    """Include dispatch and output allocation. CPU launches finish synchronously."""
    wait = float(os.getenv("PERF_WAIT_SEC", "0"))
    seconds = float(os.getenv("BENCH_SECONDS", "60"))
    if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(wait) and wait >= 0):
        raise ValueError("Expected finite BENCH_SECONDS > 0 and PERF_WAIT_SEC >= 0")
    if wait:
        print(f"等待 {wait:g} 秒以便挂载 perf...", flush=True)
        time.sleep(wait)
    print(f"开始计时，目标 {seconds:g} 秒", flush=True)
    iterations = 0
    start = time.perf_counter()
    while True:
        _result = fn()  # Keep the previous output alive through the next allocation.
        iterations += 1
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            break
    avg_ms = elapsed * 1000 / iterations
    bandwidth = bytes_moved / avg_ms / 1e6
    print(f"迭代 {iterations} 次，耗时 {elapsed:.6f} s")
    print(f"平均耗时 {avg_ms:.6f} ms，有效带宽 {bandwidth:.2f} GB/s")
    print(f"每次逻辑数据量 {bytes_moved / 1e6:.6f} MB")
    if flops is not None:
        print(f"计算量 {flops / 1e6:.4f} MFLOP，算术强度 {flops / bytes_moved:.2f} FLOP/Byte")
        print(f"计算吞吐量 {flops / avg_ms / 1e6:.3f} GFLOP/s")
    if path := os.getenv("BENCH_CSV"):
        row = dict(op=op, dtype=str(dtype).split(".")[-1], threads=os.getenv("OMP_NUM_THREADS", "default"),
                   seconds=elapsed, iterations=iterations, mean_ms=avg_ms, effective_GB_s=bandwidth,
                   GFLOP_s=flops / avg_ms / 1e6 if flops is not None else "", max_abs_err=max_abs_err)
        with open(path, "a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
