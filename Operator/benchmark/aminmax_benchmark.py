import torch

from _cpu_bench import load_op, measure

my_aminmax = load_op("aminmax")

# ========== 构造典型用例 ==========
# 用例: input=[4096, 256], dtype=float16, dim=1, keepdim=False
# value_range=[-1, 1], 输出 shape=[4096]
device = "cpu"
dtype = torch.float16

R, C = 4096, 256
dim = 1
keepdim = False

x = torch.empty((R, C), dtype=dtype, device=device).uniform_(-1, 1)

print(f"用例: input={tuple(x.shape)}, dtype={dtype}, dim={dim}, keepdim={keepdim}")
print(f"value_range=[-1, 1]")
print(f"输出 shape: min=[{R}], max=[{R}]")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_aminmax(x, dim=dim, keepdim=keepdim)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：CPU 上 fp32 的 torch.aminmax
ref_x = x.cpu().float()
ref_min, ref_max = torch.aminmax(ref_x, dim=dim, keepdim=keepdim)

actual_min, actual_max = my_aminmax(x, dim=dim, keepdim=keepdim)
actual_min = actual_min.cpu().float()
actual_max = actual_max.cpu().float()

print(f"actual min shape: {tuple(actual_min.shape)}, max shape: {tuple(actual_max.shape)}")
print(f"ref  min shape: {tuple(ref_min.shape)}, max shape: {tuple(ref_max.shape)}")

# --- min 一致性 ---
min_abs_err = (actual_min - ref_min).abs().max().item()
denom_min = ref_min.abs().clamp_min(1e-3)
min_rel_err = ((actual_min - ref_min).abs() / denom_min).max().item()
print(f"min max_abs_err = {min_abs_err:.3e}")
print(f"min max_rel_err = {min_rel_err:.3e}")
assert min_abs_err < 1e-2, f"min 绝对误差超限: {min_abs_err}"

# --- max 一致性 ---
max_abs_err = (actual_max - ref_max).abs().max().item()
denom_max = ref_max.abs().clamp_min(1e-3)
max_rel_err = ((actual_max - ref_max).abs() / denom_max).max().item()
print(f"max max_abs_err = {max_abs_err:.3e}")
print(f"max max_rel_err = {max_rel_err:.3e}")
assert max_abs_err < 1e-2, f"max 绝对误差超限: {max_abs_err}"

# --- min <= max 的结构性校验 ---
assert (actual_min <= actual_max).all(), "存在 min > max 的元素"
print("min <= max 结构校验通过")

max_abs_err = max(min_abs_err, max_abs_err)
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
elem_size = x.element_size()   # fp16 = 2 bytes
bytes_moved = (R * C + 2 * R) * elem_size
print(f"比较操作数 {2 * R * C / 1e6:.4f} M")
measure(lambda: my_aminmax(x, dim=dim, keepdim=keepdim), op="aminmax", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved)
