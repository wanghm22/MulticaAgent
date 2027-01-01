import torch

from _cpu_bench import load_op, measure

my_topk = load_op("topk")

# ========== 构造典型用例 ==========
# 用例: input=[1048576] (1D, 1M 元素), dtype=float16, k=10, dim=-1, largest=True
# value_range=[-1, 1]
device = "cpu"
dtype = torch.float16

L = 1048576          # 1M 元素
k = 10
dim = -1
largest = True
sorted_flag = True

x = torch.empty((L,), dtype=dtype, device=device).uniform_(-1, 1)

print(f"用例: input={tuple(x.shape)}, dtype={dtype}, k={k}, dim={dim}, largest={largest}")
print(f"value_range=[-1, 1]")
print(f"输出 shape: values=[{k}], indices=[{k}]")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_topk(x, k, dim, largest, sorted_flag)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：CPU 上 fp32 的 torch.topk
ref_x = x.cpu().float()
ref_values, ref_indices = torch.topk(ref_x, k, dim=dim, largest=largest, sorted=sorted_flag)

actual_values, actual_indices = my_topk(x, k, dim, largest, sorted_flag)
actual_values = actual_values.cpu().float()
actual_indices = actual_indices.cpu()

print(f"actual values shape: {tuple(actual_values.shape)}, indices shape: {tuple(actual_indices.shape)}")
print(f"ref  values shape: {tuple(ref_values.shape)}, indices shape: {tuple(ref_indices.shape)}")

# --- 4a. 值一致性 ---
max_abs_err = (actual_values - ref_values).abs().max().item()
denom = ref_values.abs().clamp_min(1e-3)
max_rel_err = ((actual_values - ref_values).abs() / denom).max().item()
print(f"values max_abs_err = {max_abs_err:.3e}")
print(f"values max_rel_err = {max_rel_err:.3e}")
assert max_abs_err < 1e-2, f"values 绝对误差超限: {max_abs_err}"

# --- 4b. 索引一致性 ---
# 注意：当存在重复值时，topk 的索引不唯一，不能直接比对 indices
# 用 gather 校验：x[indices] 应该等于 values
gathered = x.cpu().float().gather(0, actual_indices)
gather_err = (gathered - actual_values).abs().max().item()
print(f"gather 校验 max_err = {gather_err:.3e}")
assert gather_err < 1e-2, f"gather 校验失败: {gather_err}"

# --- 4c. 索引是否真的指向最大的 k 个（集合一致性）---
# 排序后比对值集合，避免重复值导致的索引顺序歧义
actual_sorted_vals = actual_values.sort(descending=largest).values
ref_sorted_vals = ref_values.sort(descending=largest).values
set_err = (actual_sorted_vals - ref_sorted_vals).abs().max().item()
print(f"排序后值集合 max_err = {set_err:.3e}")
assert set_err < 1e-2, f"值集合不一致: {set_err}"

assert actual_indices.unique().numel() == k, "存在重复索引"
torch.testing.assert_close(actual_values, ref_values, atol=0, rtol=0)
torch.testing.assert_close(gathered, actual_values, atol=0, rtol=0)
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
# 沿用原脚本，只计读取输入。
elem_size = x.element_size()   # fp16 = 2 bytes
bytes_moved = L * elem_size
measure(lambda: my_topk(x, k, dim, largest, sorted_flag), op="topk", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved)
