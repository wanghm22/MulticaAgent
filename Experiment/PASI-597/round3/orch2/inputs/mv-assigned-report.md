#### P597-R3-MV-O2-MATCG → Orchestrator Agent2（P2）

只让矩阵行load绕过L1。

base_candidate_id=`r1_o0_mv`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_mv_o0_row_kernel:73–79`。

单变量/明确设计：A load cache_modifier=.cg。固定配置：`{"BLOCK":1024,"grid":[160],"num_warps":4,"num_stages":1,"A_load":".cg","vec_load":"unchanged","eviction_policy":"none"}`。

文档来源：`Memory.md`（Solution 1–2：数据供给与复用层次的对照假设）；`Optimization/Memory/gemv.md`（优化一、二、四：复用向量，改变分块/归约组织；保留真实全量读取与 FP32。）

排重与选择依据：R2失败项针对vec的 .ca+evict_last；本项只改A为合法独立.cg，无eviction hint。abs的.cg历史不代表mv同一实验。

1. 复制同一 winner，仅给 _mv_o0_row_kernel 的 A 行 tl.load 设置 cache_modifier=".cg"；vec 的 tl.load 和其余代码逐条保持。
2. 不附加任何 eviction_policy，保持4warps、1stage、grid160、FP32乘积归约；不能重试此前不支持的 .ca+evict_last。
3. 检查生成 PTX 确实改变 A 的缓存请求且可在SM80编译；若相同标equivalent，若编译不支持标rejected。
4. 原正确性、每次替换A/vec和fallback通过后测相同hot-graph，不flush、不缓存vec值。

预期影响指标（待验证）：完整 graph median/P95；A访存指令cache修饰符；真实L1/L2/DRAM变化仍unknown。

兼容性/正确性风险：热L2输入下绕过L1可能更慢；无动态计数器不能预断缓存冲突。

验证：统一validation_contract，加上原mv目标/smoke；更新输入后结果仍真实重算。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
