import torch

from _cpu_bench import load_op, measure

my_conv2d = load_op("conv2d")

# ========== 构造典型用例 ==========
# 用例: x=[2,64,32,32], filter=[64,64,3,3], bias=[64]
# dtype=float16, strides=[1,1], pads=[1,1,1,1], dilations=[1,1]
# value_range: x [-1,1], filter [-1,1], bias [-0.1,0.1]
# same padding, 输出 [2,64,32,32]
device = "cpu"
dtype = torch.float16

N, C_in, H, W = 2, 64, 32, 32
C_out, Kh, Kw = 64, 3, 3

x = torch.empty((N, C_in, H, W), dtype=dtype, device=device).uniform_(-1, 1)
weight = torch.empty((C_out, C_in, Kh, Kw), dtype=dtype, device=device).uniform_(-1, 1)
bias = torch.empty((C_out,), dtype=dtype, device=device).uniform_(-0.1, 0.1)

strides = (1, 1)
padding = (1, 1, 1, 1)     # 用例声明的 4 元素 padding（仅用于记录 / 输出尺寸计算）
dilations = (1, 1)
groups = 1

# conv2d 接口接受 int 或 2 元素 padding，
# 这里把 4 元素对称 padding 转成 (pad_h, pad_w)。
# 4 元素顺序按 (left, right, top, bottom) 理解，对称时等价于 (top, left)。
padding_2 = (padding[2], padding[0]) if len(padding) == 4 else padding

print(f"用例: x={tuple(x.shape)}, weight={tuple(weight.shape)}, bias={tuple(bias.shape)}")
print(f"dtype={dtype}, strides={strides}, pads={padding}, dilations={dilations}, groups={groups}")
print(f"输出 shape: [{N}, {C_out}, {H}, {W}]")

# ========== 预热 ==========
print("\n预热中...")
for _ in range(5):
    _ = my_conv2d(x, weight, bias, strides, padding_2, dilations, groups)
print("预热完成")

# ========== 正确性验证 ==========
print("\n--- 正确性验证 ---")
# 参考实现：官方 torch.conv2d，fp32，在 CPU 上算
# 注意：torch.conv2d 对 2D 卷积只接受 int 或 2 元素 padding，所以传 padding_2
ref_x = x.cpu().float()
ref_w = weight.cpu().float()
ref_b = bias.cpu().float()
ref_out = torch.conv2d(ref_x, ref_w, ref_b, strides, padding_2, dilations, groups)

# 被测：Triton CPU conv2d，fp16，在原 device 上算
actual_out = my_conv2d(x, weight, bias, strides, padding_2, dilations, groups).cpu().float()

max_abs_err = (actual_out - ref_out).abs().max().item()
denom = ref_out.abs().clamp_min(1e-3)
max_rel_err = ((actual_out - ref_out).abs() / denom).max().item()

# 混合判据：|a-b| <= atol + rtol*|b|
atol, rtol = 1e-2, 1e-2
allowed = atol + rtol * ref_out.abs()
violations = ((actual_out - ref_out).abs() > allowed).sum().item()
total = ref_out.numel()

print(f"输出 shape: {tuple(actual_out.shape)}")
print(f"max_abs_err = {max_abs_err:.3e}")
print(f"max_rel_err = {max_rel_err:.3e}")
print(f"超限元素数: {violations} / {total}")
assert violations == 0, f"有 {violations} 个元素超出容差 (atol={atol}, rtol={rtol})"
torch.testing.assert_close(actual_out, ref_out, atol=atol, rtol=rtol)
print("正确性验证通过 ✓")

# ========== 性能测试 ==========
H_out = (H + 2 * padding_2[0] - dilations[0] * (Kh - 1) - 1) // strides[0] + 1
W_out = (W + 2 * padding_2[1] - dilations[1] * (Kw - 1) - 1) // strides[1] + 1
elem_size = x.element_size()   # fp16 = 2 bytes
bytes_moved = (N * C_in * H * W + C_out * C_in * Kh * Kw + C_out + N * C_out * H_out * W_out) * elem_size
flops = 2.0 * N * C_out * H_out * W_out * C_in * Kh * Kw
measure(lambda: my_conv2d(x, weight, bias, strides, padding_2, dilations, groups), op="conv2d", dtype=dtype,
        max_abs_err=max_abs_err, bytes_moved=bytes_moved, flops=flops)
