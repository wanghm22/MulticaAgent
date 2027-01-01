import torch

from _cpu_bench import load_op, measure

my_softmax = load_op("softmax")

# ========== 构造典型用例 ==========
# 用例: input=[1024, 1024], dtype=float16, dim=-1
# value_range=[-1, 1], 沿最末维归约
device = "cpu"
dtype = torch.float16

R, C = 1024, 1024
dim = -1

x = torch.empty((R, C), dtype=dtype, device=device).uniform_(-1, 1)

print(f"用例: input={tuple(x.shape)}, dtype={dtype}, dim={dim}")
print(f"value_range=[-1, 1]")
print(f"输出 shape: [{R}, {C}]")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_softmax(x, dim)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：CPU 上 fp32 的 torch.softmax
ref_x = x.cpu().float()
ref_out = torch.softmax(ref_x, dim=dim)

actual_out = my_softmax(x, dim).cpu().float()

print(f"actual output shape: {tuple(actual_out.shape)}")
print(f"ref  output shape: {tuple(ref_out.shape)}")

# --- 4a. 逐元素误差 ---
max_abs_err = (actual_out - ref_out).abs().max().item()
denom = ref_out.abs().clamp_min(1e-3)
max_rel_err = ((actual_out - ref_out).abs() / denom).max().item()
print(f"max_abs_err = {max_abs_err:.3e}")
print(f"max_rel_err = {max_rel_err:.3e}")
assert max_abs_err < 1e-2, f"绝对误差超限: {max_abs_err}"

# --- 4b. 概率归一化校验：每行之和应为 1 ---
row_sum = actual_out.sum(dim=dim)
sum_err = (row_sum - 1.0).abs().max().item()
print(f"行和与 1 的最大偏差 = {sum_err:.3e}")
assert sum_err < 1e-2, f"softmax 行和不为 1: {sum_err}"

# --- 4c. 非负性校验：输出应该全 >= 0 ---
assert (actual_out >= 0).all(), "存在负值输出"
print("非负性校验通过")
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
elem_size = x.element_size()   # fp16 = 2 bytes
bytes_moved = (R * C + R * C) * elem_size
print(f"估算算术强度 {4 * R * C / bytes_moved:.2f} FLOP/Byte")
measure(lambda: my_softmax(x, dim), op="softmax", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved)
