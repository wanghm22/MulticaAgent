#### P597-R3-CONV2D-O2-SPATIAL16 → Orchestrator Agent2（P1）

QP GEMM 的空间 tile 32→16。

base_candidate_id=`r2_o0_conv2d`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_conv2d_patch_gemm_kernel:372–396、forward:401–561`。

单变量/明确设计：仅 GEMM 空间 BM 32→16。固定配置：`{"patch":[576,2048],"producer_grid":[72,16],"BM":16,"BN":32,"BK":32,"gemm_grid":[128,2],"num_warps":4,"num_stages":2}`。

文档来源：`Utilization.md`（Solution 4、6：并行负载与状态规模）；`Optimization/Utilization/gemm.md`（优化三、四、五：迁移微块与依赖生命周期原则到 SM80 tl.dot，不使用 smt/TLE。）

排重与选择依据：R2 试过旧 PQ 布局的输出通道 BN16（18.48320 µs）；本项改变的是当前 QP 的空间 BM，两个轴不同。

1. 复制同一 winner，QP producer 与 patch 形状保持；将 GEMM 的 p=pid0*16+arange(16)、acc=[16,32]、grid=(128,2)。
2. q32 和 co32 保持，A 变为 [16,32]、B 仍 [32,32]，18 次 FP32 dot；不同时调 warp、BK 或 producer。
3. bias 按 co 广播，trans(acc) 以 [32,16] 按原 spatial=(p//1024)*65536+p%1024 写 NCHW，所有 co/p mask 保留；每个输出恰写一次。
4. 检查 256 CTA 和资源；原正确性及 ctx/backward 不回归后独立测两核总时间。

预期影响指标（待验证）：完整 graph median/P95；GEMM CTA128→256、每 CTA 状态和 dot 效率。

兼容性/正确性风险：更多 CTA 会重读 weight/patch 并增加调度成本；不能从更大网格直接宣称利用率上升。

验证：统一validation_contract，加上原 conv smoke；上下相邻16像素 tile、batch边界；原 mixed 容差不变。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
