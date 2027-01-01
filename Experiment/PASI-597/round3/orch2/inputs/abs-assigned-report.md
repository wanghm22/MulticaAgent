#### P597-R3-ABS-O2-PACKED64 → Orchestrator Agent2（P2）

两份 FP32 以一个 64 位字清除符号位。

base_candidate_id=`r1_o0_abs`；source=本算子上述current_source；bottleneck=`insufficient_data`，Memory为低置信度主假设。目标：`_abs_cuda_flat_kernel:36–40、_launch_cuda_flat:56–60`。

单变量/明确设计：相同 1024 个逻辑元素/CTA 的打包表示。固定配置：`{"packed_words":524288,"BLOCK_WORDS":512,"grid":[1024],"num_warps":4,"num_stages":1,"mask":"0x7fffffff7fffffff"}`。

文档来源：`Compute.md`（Solution 1：仅迁移宽操作数原则到 CUDA 整数指令，不使用 RVV）；`Optimization/Memory/elementwise-fusec.md`（优化四：一维扁平化：沿连续元素组织 CUDA 访存；不迁移 K3 grid 限制。）

排重与选择依据：前两轮只有 flat、tile、warp 与 cache 方向；这是新增表示方案，保持逻辑 CTA 覆盖不变。

1. 保留原 flat 核作退路，新增 uint64 指针核：将 A/Out 指针 cast 为 tl.pointer_type(tl.uint64)，每 CTA 处理 512 个 64 位字，等价于原 1024 个 FP32 元素。
2. 一次 .ca load 后对每字按位 AND 0x7fffffff7fffffff，再 .wb store；这是清除两个 IEEE FP32 符号位，不作数值类型转换。N_WORDS=524288、grid1024、4warps/1stage。
3. 仅在原 _use_cuda_flat 成立且输入/输出 data_ptr 都 8 字节对齐、元素数为偶数时启用；不满足对齐时调用未修改原 flat 核。abs_ 同指针时每个字只读写一次。
4. 检查编译 PTX 的 64 位 load/AND/store 是否产生独立实现；若编译器原核已等价打包，报告 equivalent。
5. 额外核对 ±0、±inf、NaN、负 NaN、次正规数与随机 FP32 位型；对偏移 1 个 FP32 的连续视图核对退路。有限值与符号位应精确符合 abs。

预期影响指标（待验证）：完整 graph median/P95；访存/清符号指令数量、整数 64 位路径资源；总字节不变。

兼容性/正确性风险：未对齐指针不能走 packed load；需同时检查 out。；GPU tl.abs 对 NaN payload 的行为须检查；不能以位型改变放宽公开数值语义。

验证：统一validation_contract，加上原 abs smoke；目标 abs_ 对象身份；偏移/特殊位型探针；复测生成指令是否与原核不同。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。
