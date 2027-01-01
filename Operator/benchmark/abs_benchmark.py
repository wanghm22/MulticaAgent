import torch

from _cpu_bench import load_op, measure

my_abs = load_op("abs")

# ========== 构造典型用例 ==========
device = "cpu"
shape = (1024, 1024)
dtype = torch.float32

inp = torch.empty(shape, dtype=dtype, device=device).uniform_(-10, 10)
print(f"用例: shape={shape}, dtype={dtype}, value_range=[-10, 10]")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_abs(inp)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
ref_inp = inp.cpu()
ref_out = torch.abs(ref_inp)
actual_out = my_abs(inp).cpu()

max_abs_err = (actual_out - ref_out).abs().max().item()
denom = ref_out.abs().clamp_min(1e-8)
max_rel_err = ((actual_out - ref_out).abs() / denom).max().item()

print(f"max_abs_err = {max_abs_err:.3e}")
print(f"max_rel_err = {max_rel_err:.3e}")
assert max_abs_err < 1e-5, f"绝对误差超限: {max_abs_err}"
assert max_rel_err < 1e-4, f"相对误差超限: {max_rel_err}"
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
bytes_moved = inp.numel() * inp.element_size() * 2
measure(lambda: my_abs(inp), op="abs", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved)
