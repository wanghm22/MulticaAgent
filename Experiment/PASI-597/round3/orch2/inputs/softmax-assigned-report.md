#### P597-R3-SOFTMAX-O2-HALVES512 → Orchestrator Agent2（P2）

一行拆为两个512向量的稳定归约。

base_candidate_id=`r2_o0_softmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_softmax_sm80_row_kernel:448–470、softmax_out:473–574`。

单变量/明确设计：同一行的max/sum归约分解。固定配置：`{"HALF":512,"grid":[1024],"num_warps":1,"num_stages":1,"arithmetic":"FP32"}`。

文档来源：`Compute.md`（Solution 5：缩短/重排依赖链）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Memory/reduction.md`（优化一、四：单次读取，归约中间值留在寄存器；保留 FP32 算术。）；`Optimization/Compute/reduction.md`（优化一、二、六：保持单位元、FP32 和唯一索引；不采用文档的容差放宽建议。）

排重与选择依据：前轮仅行数/warp/持久调度；本项在当前单warp行内改变两个归约树的分解方式。

1. 复制同一winner，新fast核每CTA仍一行，j=arange(512)，加载x0=input[row,j]及x1=input[row,j+512]，升FP32。
2. 分别求m0/m1，再maximum(m0,m1,propagate_nan=ALL)为共同m；m=-inf时置0，保留原稳定性。
3. 计算e0=exp(x0-m)、e1=exp(x1-m)，共同z=sum(e0)+sum(e1)为FP32；分别e0/z、e1/z后以原out dtype写两个真实区间，不省任何元素或exp。
4. grid1024/1warp/1stage、原guard/API/fallback不变；不加临时tensor或第二个kernel。检查生成代码，等价则报告equivalent。
5. 原目标/行和/非负阈值与smoke先过，额外大范围有限值、半行极端值、NaN/inf/全-inf行对比原语义，再独立实测。

预期影响指标（待验证）：graph median/P95；max/sum指令依赖、registers与exp排程。

兼容性/正确性风险：两个归约结果共同存活可能增加状态；编译器也可能回到原布局。；sum关联顺序改变，必须满足原阈值并保留全-inf NaN。

验证：统一validation_contract，加上原有限输入逐元素/行和/非负；特殊值另以torch语义equal_nan核对，不能对NaN套非负断言。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
