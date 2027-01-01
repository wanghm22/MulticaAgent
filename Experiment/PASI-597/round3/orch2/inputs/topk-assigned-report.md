#### P597-R3-TOPK-O2-LOCALWARPS8 → Orchestrator Agent2（P2）

局部32位选择核使用八个warp。

base_candidate_id=`r2_o0_topk`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`topk:96–176`。

单变量/明确设计：local num_warps 4→8。固定配置：`{"local_BLOCK":4096,"local_grid":[256],"local_warps":8,"merge_BLOCK":4096,"merge_warps":8,"scratch":[256,10],"num_stages":1}`。

文档来源：`Utilization.md`（Solution 4、6：归约线程分配/寄存器）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）

排重与选择依据：R1的8warp full sort为不同算法；当前uint32 repeated-max local核尚未试8warp。

1. 复制同一winner，唯一性能变量为local kernel launch num_warps=8；BLOCK4096/grid256、localU32编码/10轮唯一max、1stage保持。
2. 原int64 scratch、merge核及1CTA/8warps/1stage不动；原guard/grad fallback和每次重算保持。
3. 核对local每线程key状态、跨warp归约通信、registers/shared/spills和实际warp数；不同时改merge表示或block。
4. 原精确topk全部通过后独立测完整两kernel并复测；不以local寄存器减少直接宣称整体收益。

预期影响指标（待验证）：完整 graph median/P95；local寄存器、归约shared/指令数和通信。

兼容性/正确性风险：更多warp增加跨warp同步与线程调度，可能慢于当前4warp。

验证：统一validation_contract，加上原全部topk精确语义用例；全等值、NaN/-inf、同块10个最大值。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
