import torch

from _cpu_bench import load_op, measure

my_mm = load_op("mm")

# ========== 构造典型用例 ==========
# 用例: a = [15, 160], b = [160, 1024], dtype=float16, value_range=[-1, 1]
# 输出: [15, 1024], fp32 累加
device = "cpu"
M, K, N = 15, 160, 1024
dtype = torch.float16

a = torch.empty((M, K), dtype=dtype, device=device).uniform_(-1, 1)
b = torch.empty((K, N), dtype=dtype, device=device).uniform_(-1, 1)

print(f"用例: a={tuple(a.shape)}, b={tuple(b.shape)}, dtype={dtype}, value_range=[-1, 1]")
print(f"输出 shape: [{M}, {N}]")
print(f"a 元素数: {a.numel()}, b 元素数: {b.numel()}")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_mm(a, b)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：用 float32 在 CPU 上算，与输出的浮点值比对
# 注意：mm 的累积误差比 abs 大，容差要放宽
ref_a = a.cpu().float()
ref_b = b.cpu().float()
ref_out = torch.mm(ref_a, ref_b)           # [15, 1024] float32

actual_out = my_mm(a, b).cpu().float()       # [15, 1024] float32

max_abs_err = (actual_out - ref_out).abs().max().item()
denom = ref_out.abs().clamp_min(1e-3)      # mm 结果可能接近 0，分母保护放宽
max_rel_err = ((actual_out - ref_out).abs() / denom).max().item()

print(f"max_abs_err = {max_abs_err:.3e}")
print(f"max_rel_err = {max_rel_err:.3e}")
# mm 用 fp16 输入、fp32 累加，容差比 abs 宽
assert max_abs_err < 1e-2, f"绝对误差超限: {max_abs_err}"
assert max_rel_err < 1e-2, f"相对误差超限: {max_rel_err}"
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
elem_size = a.element_size()   # fp16 = 2 bytes
bytes_moved = (M * K + K * N + M * N) * elem_size
flops = 2.0 * M * N * K
measure(lambda: my_mm(a, b), op="mm", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved, flops=flops)
