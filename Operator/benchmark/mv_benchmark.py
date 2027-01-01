import torch

from _cpu_bench import load_op, measure

my_mv = load_op("mv")

# ========== 构造典型用例 ==========
# 用例: matrix = [160, 1024], vector = [1024], dtype=float16, value_range=[-1, 1]
# 输出: [160], fp32 累加后转回 fp16
device = "cpu"
N, M = 160, 1024
dtype = torch.float16

mat = torch.empty((N, M), dtype=dtype, device=device).uniform_(-1, 1)
vec = torch.empty((M,), dtype=dtype, device=device).uniform_(-1, 1)

print(f"用例: matrix={tuple(mat.shape)}, vector={tuple(vec.shape)}, dtype={dtype}, value_range=[-1, 1]")
print(f"输出 shape: [{N}]")
print(f"matrix 元素数: {mat.numel()}, vector 元素数: {vec.numel()}")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_mv(mat, vec)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：用 float32 在 CPU 上算，与输出的浮点值比对
# mv 会做 M=1024 次乘加累加，容差比 abs 宽
ref_mat = mat.cpu().float()
ref_vec = vec.cpu().float()
ref_out = torch.mv(ref_mat, ref_vec)       # [160] float32

actual_out = my_mv(mat, vec).cpu().float()   # [160] float32

max_abs_err = (actual_out - ref_out).abs().max().item()
denom = ref_out.abs().clamp_min(1e-3)      # mv 结果可能接近 0，分母保护放宽
max_rel_err = ((actual_out - ref_out).abs() / denom).max().item()

print(f"max_abs_err = {max_abs_err:.3e}")
print(f"max_rel_err = {max_rel_err:.3e}")
# fp16 输入 + fp32 累加，容差比 abs 宽
assert max_abs_err < 1, f"绝对误差超限: {max_abs_err}"
assert max_rel_err < 1e-2, f"相对误差超限: {max_rel_err}"
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
elem_size = mat.element_size()   # fp16 = 2 bytes
bytes_moved = (N * M + M + N) * elem_size
flops = 2.0 * N * M
measure(lambda: my_mv(mat, vec), op="mv", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved, flops=flops)
