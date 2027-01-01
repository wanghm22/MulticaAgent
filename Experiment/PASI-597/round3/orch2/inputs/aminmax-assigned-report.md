#### P597-R3-AMINMAX-O2-PAIRBM16 → Orchestrator Agent2（P2）

BM16 的 min/max 合并 tuple reduction。

base_candidate_id=`r1_o1_aminmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_aminmax_bm16_kernel:189–206、aminmax:251–365`。

单变量/明确设计：同一 BM16 tile 的双树表示。固定配置：`{"BLOCK_M":16,"BLOCK_N":256,"grid":[256],"num_warps":4,"num_stages":3,"reduce":"tuple(min,max)"}`。

文档来源：`Utilization.md`（Solution 1、6：归约排程及存活状态）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Compute/reduction.md`（优化一、二、六：保持单位元、FP32 和唯一索引；不采用文档的容差放宽建议。）

排重与选择依据：R1 tuple 在 BM8/grid512 为 2.62144 µs；本项在当前 BM16/grid256 原 NaN 传播树上改变 tuple 表示，明确是新布局交互实验，不复跑 BM8。

1. 复制同一 winner，独立完成 AM-OUT-R3；target 的 BM16/BN256/grid256/4warps/3stages 保持。
2. 新增 @triton.jit combine(mna,mxa,mnb,mxb)，返回 minimum(mna,mnb,propagate_nan=ALL) 与 maximum(mxa,mxb,propagate_nan=ALL)。
3. fast 核保留单 load/FP32/±inf mask，只将两次 tl.reduce 替换为 tl.reduce((min_v,max_v),1,combine)；输出两个 FP16 张量的存储不变。
4. 记录 IR 中实际 shuffle/shared/比较指令；若编译后与原双树等价，标 equivalent，不能虚报优化。
5. 完成原目标、small_out 和特殊值，再实测完整调用；性能改动仅归因 tuple tree，不能归因共用 out 修复。

预期影响指标（待验证）：完整 graph median/P95；实际比较/通信指令、shared bytes、registers/spills。

兼容性/正确性风险：tuple 合并可能延长两个结果共同存活，反而加大资源；后端也可能生成完全相同代码。

验证：统一validation_contract，加上AM-OUT-R3；两返回值各自传播 NaN；全负/全相等/inf/±0；不放宽容差。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划性能修改，回到当前 winner 的目标核/配置；保留 AM-OUT-R3 修复，作为修复控制组另测，不把带缺陷原版冒称修复。
