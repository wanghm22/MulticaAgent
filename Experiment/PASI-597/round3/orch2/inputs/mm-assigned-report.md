#### P597-R3-MM-O2-TRANSPOSEDOT → Orchestrator Agent2（P2）

以 C 转置方向组织同一矩阵乘法。

base_candidate_id=`r2_o1_mm`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_mm_o0_smalltile_kernel:578–604、_mm_o0_smalltile:622–628`。

单变量/明确设计：dot 左右操作数/累加器方向。固定配置：`{"dot_M":32,"dot_N":16,"BK":64,"grid":[32],"num_warps":4,"num_stages":2,"output":"transpose accumulator"}`。

文档来源：`Memory.md`（Solution 2：布局连续性）；`Optimization/Utilization/gemm.md`（优化三、四、五：迁移微块与依赖生命周期原则到 SM80 tl.dot，不使用 smt/TLE。）；`Optimization/Memory/gemm.md`（优化三、四、六：保持布局一致及分块供数；不使用 K3 TCM 或硬件 pack。）；`Optimization/Utilization/gemv.md`（优化一、二、三：考察形状映射和 program 粒度，使用 CUDA 可用机制。）

排重与选择依据：新增等价矩阵映射；不是前轮 SIMT、split-K 或相同 BN16/BK32 方案。

1. 复制同一 winner，新增 exact 核计算 C^T=B^T@A^T；pid覆盖32个原N列，ns=pid*32+arange(32)，ms=arange(16)。不做 host transpose/copy。
2. 每步ks=k0+arange(64)：左操作数load B+ks[None,:]*1024+ns[:,None] 得 [32,64]，右操作数load A+ms[None,:]*160+ks[:,None] 得 [64,16]。
3. 对 ks<160、ms<15 用 other=0；acc=[32,16] FP32，三步按原 K 顺序累加，最后 trans(acc) 以 C+ms[:,None]*1024+ns[None,:] 写 [16,32]。
4. grid32/4warps/2stages 和 fast guard不变，mm/mm_out 共用；其它函数与 dtype/stride fallback 原样。
5. 收集 dot 布局转换与资源；检验转置索引、尾部和原双阈值，独立测完整调用。

预期影响指标（待验证）：graph median/P95；operand layout转换、共享内存与访存指令、实际Tensor Core指令。

兼容性/正确性风险：交换 dot 方向可能使 A/B 加载布局更差；寄存器转置有成本。；编译器累加安排改变可能影响近零相对误差，不能放宽阈值。

验证：统一validation_contract，加上原目标双阈值；非对称随机矩阵防转置误写；目标 mm_out 和 fallback。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
