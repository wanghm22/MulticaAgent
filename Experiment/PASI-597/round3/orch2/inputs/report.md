status: **ok**

PASI-613 / PASI-597，第3/3轮：7个算子×3个Orchestrator，共21项方案。本文与 plans.json 同源；JSON的 plans 为规范 optimization_plan[]。Analyze已逐一阅读七份当前winner完整代码，不实现算子、不JIT、不执行benchmark。

`bottleneck: insufficient_data`；`confidence: low`；`classification_confirmed: false`。正式Judge已核对，所有瓶颈类别只是待验证主假设；本轮不等待动态计数器，不宣称任何新方案已有收益。

共享仓库（仅供Conductor/Agent读取引用）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。任务专属checkout：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-613-ee5a6c97db5b/workdir/MulticaAgent`。相对引用均基于共享根；这些文件不是已上传给用户的附件。

## 输入与证据边界

正式Judge：`Experiment/PASI-597/round3/judge/report.md`、`Experiment/PASI-597/round3/judge/judgements.json`；交接：`Experiment/PASI-597/round3/judge-handoff.md`。已核对正式7项source/base/hash，采用其当前主假设，特别是softmax为Utilization。

性能与正确性：`Experiment/PASI-597/round2/profile/results.json`、`report.md`、`winners.json`、`target-compiler-metadata.json`、`smoke_checks.py`、`incumbent-smoke-observed.json`、`known-smoke-failures.json`，以及round1已知缺陷记录。历史排重只读本实验计划/评测事实，不读取Iteration旧实现或外部经验库。

沿用GPU0 NVIDIA A100 80GB PCIe（SM80、108 SM、40 MiB L2，UUID尾号ac9630763afd）、Python3.10.12、torch2.14.1+cu126、Triton3.8.0、FlagGems5.5.0。双卡不改变单GPU0冻结benchmark。

动态计数器因ERR_NVGPUCTRPERM缺失；IPC、实际SM/tensor/SFU利用率、DRAM bytes、stalls未知。静态CTA/SM不是occupancy；0spill不证明利用率。逻辑I/O/time不是实测DRAM带宽。conv2d patch为2359296字节，一次完整写读至少另有4718592字节，不能用漏计中间张量的强度确认Compute瓶颈。

|operator|candidate_id / 本轮base|median / repeat µs|Judge主假设（未确认）|当前热点|
|---|---|---:|---|---|
|abs|`r1_o0_abs`|3.39968 / 3.39968|Memory|flat核1024CTA×1024元素、.ca/.wb；仅abs运算，18 registers/thread。|
|aminmax|`r1_o1_aminmax`|2.50880 / 2.50880|Utilization|BM16×256单load、FP32两棵NaN传播树；generic out最后squeeze在small_out报维度错误。|
|conv2d|`r2_o0_conv2d`|13.67040 / 13.67040|Utilization|QP patch的Q8/P128 producer1152CTA；GEMM128CTA，BM32/BN32/BK32，18次dot。|
|mm|`r2_o1_mm`|2.66240 / 2.66240|Utilization|32CTA、BM16/BN32/BK64；K160分3块，末块32真实项+32零padding。|
|mv|`r1_o0_mv`|2.08896 / 2.08896|Utilization|160CTA、一整行1024点FP32 product/sum、4warps，无K循环。|
|softmax|`r2_o0_softmax`|3.27680 / 3.28704|Utilization|1024CTA、每CTA1warp/1行；稳定FP32 max→exp→sum→div，50 registers/thread。|
|topk|`r2_o0_topk`|18.46272 / 18.47296|Utilization|local256CTA×4096项的uint32十轮max；merge1CTA对2560个int64候选pad4096后十轮max。|

上轮abs/mv改善处于保守噪声界内而保留incumbent；aminmax最接近修复者2.56000 µs比incumbent 2.50880 µs慢2.04082%，略超固定2%边界，故small_out缺陷仍在。新aminmax均需修复；O0明确保留最佳无out目标核/参数，优化非目标out的真实写入路径。

## 不可变约束

- 所有计划从 operator_inputs 的同一个 op 当前 round2 winner 完整文件复制；不从 Operator/code、Iteration 旧版本或另一新候选起步。准确来源/哈希见各项。
- 保持API、dtype、out/in-place、dim/keepdim、通用fallback、Conv2d ctx/backward与现有grad guard；fast path只能基于shape/stride/dtype/device等元数据。不能缓存输入/weight/patch/结果、硬编码数值、利用分布或放宽任何数值门槛。
- 每次调用scratch必须完整真实计算并写入；全部kernel、拷贝、初始化纳入同一次完整调用。不能选择性计时、删元素、使用重复/越界topk索引。
- 本次仅静态分析和计划文件写入，不导入候选、不JIT、不执行GPU或benchmark。后续实现可并行，GPU验证必须串行；Conductor发布released.json后才执行。
- 本实验禁用Kope-mem，不读取kope目录/卡片/SQLite/历史经验库，不做记忆记录；不读Iteration旧实现，不调用外部优化代码，不提交/推送/PR、不上传已知满配额附件、不唤醒其他角色。
- 静态compiler metadata不等于实际occupancy/IPC/stall/带宽；logical bytes/time不能称为HBM带宽。所有计划的性能影响都是低置信度待测假设。

## AM-OUT-R3：三个aminmax方案共用的必需兼容性设计

当前错误定位：`Experiment/PASI-597/round2/profile/winners/aminmax.py:358` 的generic结果整理，对已经是最终rank的用户out再按原归约维度squeeze。small_out的[7]在dim=1报Dimension out of range。修复不能改变原用例。

1. 仅三个 aminmax 新候选强制应用；从各自同一个 current_source 独立实现，不能把 incumbent small_out 豁免传给新候选。先完成修复，再清楚区分兼容性 diff 和性能 diff。
2. 保存原始输入shape、规范化归约维度；推导 keepdim_shape 与最终 expected_shape。out 必须为两个 dtype/device/layout 匹配的张量，按 torch.aminmax 合法 resize/shape 语义处理；正确形状 out 保持 strides 与对象身份，空 out 调整为 expected_shape。
3. 通用指定 dim 的 out 路径先用 dense keepdim_shape 临时 min/max 执行原归约，只 squeeze 临时结果的原归约轴，再 copy_ 到最终形状的原 out；不能对已是 [7] 的 small_out 按原 dim=1 squeeze。无 out 的既有正确路径不引入这些临时/复制。
4. dim=None 的 out 也从原shape/keepdim推导结果形状，用正确 dense临时标量/全singleton结果再copy_；正确strided输出不能被flat store直接覆盖。未改动的generic/global数值计算继续原fallback，不额外扩张不支持的dtype。
5. 原target _bm16_outputs 的合法连续 out、keepdim与stride路径需保持；原no-out目标BM16/BN256/grid256/4warp/3stage是O0必须逐条保留的控制点，O1/O2只改各自计划的性能变量。
6. 验证未修改 small_out=(7,33),dim=1,keepdim=False,out=(tensor[7],tensor[7])；附加 dim=0/-1/None、keepdim两值、空out、已正确形状stride=2、target out、dtype/device报错、返回对象is与内容，guard填充值不能被改写。特殊值用NaN语义检查，不能改原断言或容差。

O0额外直接写合法out stride，须对比同源repair-only控制；冻结无out目标预期编译等价，仍需真实计时。兼容性修复、非目标改善与目标性能分别报告。O1/O2各自从同一winner重做修复，不复用别的候选文件。

## optimization_plan[]

### abs / candidate_id `r1_o0_abs`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/abs.py`；SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/abs.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/abs.md`、`Operator/benchmark/abs_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/abs.pt`。target abs_err<1e-5、rel_err<1e-4；abs/abs_ 数值与原地语义、dtype/布局回退保持。

#### P597-R3-ABS-O0-BLOCK2048 → Orchestrator Agent0（P2）

连续 tile 1024→2048。

base_candidate_id=`r1_o0_abs`；source=本算子上述current_source；bottleneck=`insufficient_data`，Memory为低置信度主假设。目标：`_abs_cuda_flat_kernel:36–40、_launch_cuda_flat:56–60`。

单变量/明确设计：每 CTA 连续元素数。固定配置：`{"BLOCK":2048,"grid":[512],"num_warps":4,"num_stages":1,"load":".ca","store":".wb"}`。

文档来源：`Memory.md`（Solution 1–2：连续分块与供数）；`Optimization/Memory/elementwise-fusec.md`（优化四：一维扁平化：沿连续元素组织 CUDA 访存；不迁移 K3 grid 限制。）

排重与选择依据：R2 BLOCK4096 为 3.44064 µs；这里仅探索尚未评测的中间粒度 2048，不复跑 4096。

1. 从 r1_o0_abs 完整文件复制，只将 _launch_cuda_flat 的 BLOCK 改为 2048、grid 改为 512；kernel 保持 pid*BLOCK+arange(BLOCK)。
2. 保留 .ca/.wb、4 warps/1 stage、单次 tl.abs 与 mask；abs 和 abs_ 使用同一 launch，1048576 元素各写一次。
3. 保存编译后每线程寄存器、spills、向量访存宽度和实际 512 CTA；不要同时改 warp 数或加入循环。
4. 按统一契约测完整 abs；额外在相同目标布局测 abs_，不把原地模式计时混入原 abs 主指标。

预期影响指标（待验证）：完整 graph median/P95/CV；CTA 数和向量访存宽度；逻辑字节数仍为 8 MiB。

兼容性/正确性风险：更大的每线程工作量可能抵消调度减少；上轮 BLOCK4096 已无稳定胜出。

验证：统一validation_contract，加上原 abs smoke；目标 abs_ 返回同一对象和存储，输入不多写。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-ABS-O1-WARP1 → Orchestrator Agent1（P2）

1024 元素 CTA 使用单 warp。

base_candidate_id=`r1_o0_abs`；source=本算子上述current_source；bottleneck=`insufficient_data`，Memory为低置信度主假设。目标：`_launch_cuda_flat:56–60`。

单变量/明确设计：num_warps 4→1。固定配置：`{"BLOCK":1024,"grid":[1024],"num_warps":1,"num_stages":1,"load":".ca","store":".wb"}`。

文档来源：`Utilization.md`（Solution 4、6：调整并行粒度并核对寄存器压力）；`Optimization/Memory/elementwise-fusec.md`（优化四：一维扁平化：沿连续元素组织 CUDA 访存；不迁移 K3 grid 限制。）

排重与选择依据：R2 测过 2 warps（3.38944 µs，噪声内），尚未测 1 warp；不重试 2 warps。

1. 复制同一 winner，仅将 exact fast launch 的 num_warps 改为 1；BLOCK1024/grid1024 与 kernel 算术不变。
2. abs/abs_ 的分派、输出分配、惰性 view guard 与 .ca/.wb 保持；不额外修改 BLOCK 或 cache。
3. 核对单 warp 实际生成的 load/store 分配、寄存器和 spills；IR 或指令等价时据实标记。
4. 原断言及原地检查通过后独立测完整目标；按两次噪声门槛判断，不能把微小差异称为收益。

预期影响指标（待验证）：graph median/P95；每 CTA 线程数与 registers/thread；实际访存指令数和宽度。

兼容性/正确性风险：单线程负责更多元素，可能增加 live registers 或降低供数并发。

验证：统一validation_contract，加上原目标和 smoke；目标形状原地/非原地数值精确一致。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

### aminmax / candidate_id `r1_o1_aminmax`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/aminmax.py`；SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/aminmax.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/aminmax.md`、`Operator/benchmark/aminmax_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/aminmax.pt`。min/max abs_err<1e-2 且 min<=max；NaN、dim/keepdim/out 语义保持。incumbent small_out 的 Dimension out of range 未修复；每个新候选必须通过，不能继承豁免。

#### P597-R3-AMINMAX-O0-OUTDIRECT → Orchestrator Agent0（P1）

保持目标最优配置，直接写非目标 out 的真实 stride。

base_candidate_id=`r1_o1_aminmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`aminmax:251–365、_bm16_outputs:225–248、_aminmax_bm16_kernel:189–206`。

单变量/明确设计：仅 out 路径的输出整理/写入组织；无 out 热核不改。固定配置：`{"target":{"BLOCK_M":16,"BLOCK_N":256,"grid":[256],"num_warps":4,"num_stages":3},"out_rows":{"BLOCK_M":8,"BLOCK_N":"max(32,next_power_of_2(N))","num_warps":4,"num_stages":1}}`。

文档来源：`Memory.md`（Solution 2、5：消除可避免的临时/复制，直接写合法 stride）；`Optimization/Memory/reduction.md`（优化一、四：单次读取，归约中间值留在寄存器；保留 FP32 算术。）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）

排重与选择依据：R2 修复者中最近的 8warps 为 2.56000 µs，对 2.50880 有 2.04082% 代价；本方案不为修复更换目标参数，新增真实 out 写入路径。

1. 复制 r1_o1_aminmax；先应用 AM-OUT-R3，使所有 out 合法形状、对象身份及 stride 语义正确。无 out 的 _use_bm16 分支、_aminmax_bm16_kernel 及 BM16/BN256/grid256/4warps/3stages 逐条保留。
2. 在 out 非空且 CUDA SM80、2D 连续 FP16/FP32、dim=1/-1、1<=N<=1024、输入与输出均无 is_neg/is_conj 时，增加直接 out 行核；M 可为 7，仅接收 keepdim=False 的 [M] 和 True 的 [M,1]。输出 dtype/device 匹配，两个输出 stride(0)>0；保守要求 inp/min_out/max_out 的 untyped_storage().data_ptr() 两两不同，否则走临时+copy 退路，避免输出互叠或覆盖未读输入。
3. 新核 BM8、BN=max(32,next_power_of_2(N))，grid=cdiv(M,8)；单 load 升 FP32，采用与目标核相同的 NaN 全传播 min/max 两树和 ±inf identity。对 [M] 与 [M,1] 的两个输出分别传 stride(0) 为 smin/smax，直接 store(min+row*smin,max+row*smax)，保留行/列尾 mask。
4. 正确形状 out 不 reshape/squeeze、不复制；空输出先按最终 expected_shape resize。exact target 且连续 out 继续优先原 BM16 核；不能让新小形状核截获无 out 主指标。其它 out 类型仍走 AM-OUT-R3 的 dense 临时+copy 退路。
5. 后续实测冻结无 out 目标，并确认编译核/配置与 incumbent 相同；另测 (7,33) 连续及 stride=2 out，相对于同源 AM-OUT-R3 修复控制组比较直接写入和临时+copy 的完整调用。两组结果分栏，不以目标 equivalent 冒称提速。
6. 原 small_out 必须 passed；补充 out 内容、返回对象 is、数据指针、keepdim 两种形状、空 out 与 stride 外 guard 区域检查。

预期影响指标（待验证）：目标无 out median/P95（预期核等价，仍须实测）；非目标 out 完整调用的 kernel/copy 数、临时字节、median/P95。

兼容性/正确性风险：out shape/resize 或 stride 推导不正确会写错；重叠/惰性输出不得进入直接核。；修复控制组仅用于归因，必须从同一个 winner 生成、单独标注，不能作为第四个提交候选。

验证：统一validation_contract，加上AM-OUT-R3 全部检查；不变 small_out；非目标直接 out 与 repair-only 控制对照；原目标实测。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划性能修改，回到当前 winner 的目标核/配置；保留 AM-OUT-R3 修复，作为修复控制组另测，不把带缺陷原版冒称修复。

#### P597-R3-AMINMAX-O1-WARPS2 → Orchestrator Agent1（P2）

BM16 两棵归约树使用两个 warp。

base_candidate_id=`r1_o1_aminmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`aminmax:251–365、_aminmax_bm16_kernel:189–206`。

单变量/明确设计：exact target 的 num_warps 4→2。固定配置：`{"BLOCK_M":16,"BLOCK_N":256,"grid":[256],"num_warps":2,"num_stages":3}`。

文档来源：`Utilization.md`（Solution 4、6：调整线程分配与通信状态）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Compute/reduction.md`（优化一、二、六：保持单位元、FP32 和唯一索引；不采用文档的容差放宽建议。）

排重与选择依据：此前 BM4/BM32、8warps 和 FP16 compare 已试；相同 BM16 的 2warps 尚未试。

1. 从同一 winner 独立复制并完成 AM-OUT-R3；不从 O0 或任意上轮修复实现起步。
2. 只把 _aminmax_bm16_kernel 的 exact target launch 改为 2 warps；BM16/BN256/grid256/3stages、单 load、FP32 两棵 NaN 全传播树和 store 保持。
3. global/generic 的 _BLOCK_M、_NUM_WARPS 不改；strided out 通过修复路径处理，不能直接沿用 flat store。
4. 核对实际 layout、跨 warp 归约通信和 registers/spills；先通过原 small_out/目标，再按契约实测，兼容性 diff 与性能 diff 分开保存。

预期影响指标（待验证）：完整 graph median/P95/CV；归约指令、shared bytes 与寄存器；实际 occupancy 未测。

兼容性/正确性风险：较少 warp 可能提高每线程状态，降低实际并行供数；不能从静态寄存器直接下占用率结论。

验证：统一validation_contract，加上AM-OUT-R3；原目标和 NaN/inf/±0 的 min/max；原数值阈值不变。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划性能修改，回到当前 winner 的目标核/配置；保留 AM-OUT-R3 修复，作为修复控制组另测，不把带缺陷原版冒称修复。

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

### conv2d / candidate_id `r2_o0_conv2d`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/conv2d.py`；SHA256 `6fc8bd5346c5041095da22110bbde6b089b4b6998548dbed32443ba360fe4bfc`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/conv2d.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/conv2d.md`、`Operator/benchmark/conv2d_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/conv2d.pt`。保持 NCHW、bias、stride/padding/dilation/groups 及回退；FP16 输入/输出、FP32 累加；每元素 abs_err<=0.01+0.01*abs(ref)，violations=0。

#### P597-R3-CONV2D-O0-PATCHP256 → Orchestrator Agent0（P1）

QP patch producer 的连续空间 tile 扩为 256。

base_candidate_id=`r2_o0_conv2d`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_conv2d_im2col_kernel:354–368、forward:401–561`。

单变量/明确设计：producer 的 P tile 128→256。固定配置：`{"patch":[576,2048],"producer_qp":[8,256],"producer_grid":[72,8],"gemm_grid":[64,2],"BM":32,"BN":32,"BK":32,"num_warps":4,"num_stages":2}`。

文档来源：`Utilization.md`（Solution 4、6：调整 producer 负载与寄存器）；`Optimization/Memory/gemm.md`（优化三、四、六：保持布局一致及分块供数；不使用 K3 TCM 或硬件 pack。）

排重与选择依据：当前 QP producer 是 R2 新胜者；Q8/P256 尚未测，旧 PQ 的其它配置不复用。

1. 复制 r2_o0_conv2d 完整文件；保留 patch[q,p] 布局和 GEMM 核逐条不变，只改 producer p=pid1*256+arange(256)、grid=(72,8)。
2. q=pid0*8+arange(8)、所有 batch/ci/kh/kw 与 padding 映射保持；每次重建完整 patch[576,2048]，other=0，4warps/2stages 不变。
3. 核对 576 个 CTA 无重叠覆盖 1179648 个 patch 元素；256 像素块按原公式跨输出行，边界 ih/iw mask 不能省。
4. 收集 producer 资源；原混合数值阈值通过后测两核完整调用。允许另列 producer/GEMM 时间诊断，但不能扣除 patch 创建或只报 GEMM。

预期影响指标（待验证）：两核总 graph median/P95；producer CTA 数、访存指令和临时 patch 字节（形状不变）。

兼容性/正确性风险：更大的 producer tile 增加寄存器且可能降低并发；阶段占比未知。

验证：统一validation_contract，加上原 conv smoke；patch 的角点/行边界/batch 边界与定义核对；保持 ctx 和 backward。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-CONV2D-O1-QPBK64 → Orchestrator Agent1（P1）

当前 QP 布局上的 GEMM K tile 32→64。

base_candidate_id=`r2_o0_conv2d`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_conv2d_patch_gemm_kernel:372–396、forward:401–561`。

单变量/明确设计：仅 GEMM BK 32→64。固定配置：`{"patch":[576,2048],"producer_qp":[8,128],"producer_grid":[72,16],"BM":32,"BN":32,"BK":64,"gemm_grid":[64,2],"num_warps":4,"num_stages":2}`。

文档来源：`Utilization.md`（Solution 1：K 循环组织）；`Optimization/Utilization/gemm.md`（优化三、四、五：迁移微块与依赖生命周期原则到 SM80 tl.dot，不使用 smt/TLE。）；`Optimization/Memory/gemm.md`（优化三、四、六：保持布局一致及分块供数；不使用 K3 TCM 或硬件 pack。）

排重与选择依据：R2 BK64 在旧 patch[p,q] 为16.19968 µs；当前 patch[q,p] 为13.67040 µs，是改变 A 供数布局后的新单变量重测，不复跑旧实现。

1. 复制同一 r2_o0_conv2d；QP producer 与 patch[576,2048] 原样保留。
2. GEMM 的 q=arange(64)、start 步长64，循环覆盖 0..575 的 9 个块；A=Patch+q[None,:]*2048+p[:,None]，B=Weight+q[:,None]+co[None,:]*576。
3. BM32/BN32/grid(64,2)、FP32 dot 顺序累加、bias 一次加入及 NCHW trans(acc) store、4warps/2stages 不改；576 可整除64。
4. 检查 dot 形状、流水和资源；原断言、边界输入通过后测两核总时间，独立复测。

预期影响指标（待验证）：总 graph median/P95；K 循环次数18→9、shared/registers/spills、实际 dot 指令。

兼容性/正确性风险：更宽 K tile 可能带来更多 shared/registers；即使迭代减少也可能变慢。；FP32 加法顺序变化须通过原 mixed 阈值。

验证：统一validation_contract，加上原 benchmark violations=0；FP32 reference 原样；新增随机权重/输入及边角检查。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

### mm / candidate_id `r2_o1_mm`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/mm.py`；SHA256 `41e0d184f5ddefcdd3367c5e987802ee0b2afa5caf593036857bd33933ef76ac`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/mm.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/mm.md`、`Operator/benchmark/mm_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/mm.pt`。abs_err<1e-2、rel_err<1e-2；M=15/K=160 尾部 mask、FP32 累加与 FP16 输出；mm_out 的输出语义和通用回退保持。

#### P597-R3-MM-O0-TAIL32 → Orchestrator Agent0（P1）

固定 K160 的 64+64+32 精确尾块。

base_candidate_id=`r2_o1_mm`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_mm_o0_smalltile_kernel:578–604、_mm_o0_smalltile:622–628`。

单变量/明确设计：最后一次 dot 的 K tile 64→32。固定配置：`{"BM":16,"BN":32,"K_blocks":[64,64,32],"grid":[32],"num_warps":4,"num_stages":2}`。

文档来源：`Utilization.md`（Solution 1–2：循环尾部特化与有效工作）；`Optimization/Utilization/gemm.md`（优化三、四、五：迁移微块与依赖生命周期原则到 SM80 tl.dot，不使用 smt/TLE。）；`Optimization/Memory/gemm.md`（优化三、四、六：保持布局一致及分块供数；不使用 K3 TCM 或硬件 pack。）

排重与选择依据：R2 static unroll 为旧 BK32 的五步；本项从当前 BK64 三步中只缩最后一块，保留前两次累加顺序。

1. 复制 r2_o1_mm，新增 exact fast 核并保留原 guard；前两块 k=0..63、64..127 仍使用 BK64 的 FP16 load/FP32 dot。
2. 第三块单独使用 arange(32)+128，A[16,32]、B[32,32]，仅覆盖真实128..159；保留 M15 行 mask，N1024 对齐，不读取160..191。
3. 同一 FP32 acc 按 64、64、32 顺序更新，再一次 FP16 store；BM16/BN32/grid32/4warps/2stages、mm/mm_out helper 共用不变。
4. 核对实际最后一块 dot/加载宽度，确认少算 padding 而未少算真实项；记录资源及总 GPU 时间，编译等价则报告 equivalent。
5. 通过原绝对/相对双阈值、目标 mm_out 对象/内容和不同随机输入后独立测量。

预期影响指标（待验证）：graph median/P95；无效 K32 的加载掩码和 Tensor Core 工作、指令数/寄存器/流水。

兼容性/正确性风险：显式分开尾块可能破坏编译器软件流水；减少 padding 计算未必减少时间。

验证：统一validation_contract，加上原双阈值及 smoke；M尾行、近零输出、mm_out/strided fallback。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-MM-O1-WARPS2 → Orchestrator Agent1（P2）

当前 BK64 Tensor Core tile 改为两个 warp。

base_candidate_id=`r2_o1_mm`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_mm_o0_smalltile:622–628`。

单变量/明确设计：num_warps 4→2。固定配置：`{"BM":16,"BN":32,"BK":64,"grid":[32],"num_warps":2,"num_stages":2}`。

文档来源：`Utilization.md`（Solution 4、6：线程分配与资源）；`Optimization/Utilization/gemm.md`（优化三、四、五：迁移微块与依赖生命周期原则到 SM80 tl.dot，不使用 smt/TLE。）

排重与选择依据：前两轮未测当前 BK64 下的2warps；不是重跑 BN16 或 static unroll。

1. 复制同一 winner，只将 _mm_o0_smalltile 的 num_warps 改为2；BM16/BN32/BK64/grid32/2stages 保持。
2. 0、64、128 三次 K 循环、K<160 的双操作数 other=0、M15 mask 与 FP32 dot 不改。
3. 核对 SM80 Tensor Core lowering 接受2warps并实际采用新 layout；不支持时明确 rejected，不改精度或替换为SIMT。
4. 原目标/mm_out/smoke 通过后独立实测；记录寄存器/shared/真实launch，不能由减少线程数推断 SM 覆盖率变化。

预期影响指标（待验证）：完整 graph median/P95；每 CTA 指令分配和 registers/shared/spills。

兼容性/正确性风险：更少 warp 可能降低 dot 供数并行度或不被当前 layout 支持；小网格仍32CTA。

验证：统一validation_contract，加上原 mm 双阈值；尾 K32、M15及out写入语义。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

### mv / candidate_id `r1_o0_mv`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/mv.py`；SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mv.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/mv.md`、`Operator/benchmark/mv_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/mv.pt`。abs_err<1、rel_err<1e-2；FP32 乘积归约、输出 dtype、形状/stride/回退语义保持。

#### P597-R3-MV-O0-WARPS2 → Orchestrator Agent0（P2）

完整一行归约使用两个 warp。

base_candidate_id=`r1_o0_mv`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`mv:95–120`。

单变量/明确设计：num_warps 4→2。固定配置：`{"BLOCK":1024,"grid":[160],"num_warps":2,"num_stages":1}`。

文档来源：`Utilization.md`（Solution 4、6：线程分配与状态）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Utilization/gemv.md`（优化一、二、三：考察形状映射和 program 粒度，使用 CUDA 可用机制。）

排重与选择依据：R2只试1warp（2.12992）与2行4warp（2.03776，未越噪声）；未试1行2warp。

1. 复制 r1_o0_mv，只将 exact row kernel 的 launch num_warps 改为2；BLOCK1024/grid160/1stage 不变。
2. 一次完整A行与vec load升FP32、product、单次tl.sum和最终FP16 store逐条保留；不加K循环或scratch。
3. 检查2warp归约通信、资源与真实配置，原断言/随机输入/stride fallback 通过后实测完整mv。
4. 与同一incumbent独立复测；即使比旧2.03776 µs观测更快，也只按本轮配对噪声门槛判定。

预期影响指标（待验证）：graph median/P95/CV；归约shared与registers/spills。

兼容性/正确性风险：2warp可能减少通信也可能加大每线程负担；短核噪声不能忽略。

验证：统一validation_contract，加上原abs<1/rel<1e-2阈值与全部mv smoke；随机vec每次改变。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-MV-O1-PAIRHALVES → Orchestrator Agent1（P1）

两段512乘积先在lane内相加再归约。

base_candidate_id=`r1_o0_mv`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_mv_o0_row_kernel:73–79、mv:95–120`。

单变量/明确设计：同 CTA 的归约树分解。固定配置：`{"HALF":512,"grid":[160],"num_warps":4,"num_stages":1,"accumulator":"FP32"}`。

文档来源：`Compute.md`（Solution 2、5：FP32 FMA与依赖组织）；`Optimization/Memory/gemv.md`（优化一、二、四：复用向量，改变分块/归约组织；保留真实全量读取与 FP32。）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）

排重与选择依据：R1四行K256循环及跨CTA split-K已慢；本项一行单CTA、两个完整512向量，无循环或merge，是不同归约树。

1. 复制同一 winner，新 fast 核每 CTA 仍只负责一行；j=arange(512)，分别加载 A[row, j]、A[row,j+512] 和 vec[j]、vec[j+512]，全部先转FP32。
2. 计算 p=tl.fma(a0,b0,a1*b1)，得到每lane两项和，再 tl.sum(p,0) 写同一行FP16；真实1024项全部参与，无中间全局tensor、无额外launch。
3. grid160/4warps/1stage、原 exact guard 不变；generic mv_kernel不改。保持NaN/inf乘法传播，不用FP16乘积/累加。
4. 核对较短归约树、FMA与加载的真实生成指令和资源；若编译等价据实记录。
5. 原冻结目标与smoke先过；附加交错正负/近零和不同seed，确认重排仍满足原abs/rel阈值，随后独立实测。

预期影响指标（待验证）：graph median/P95；归约链与向量寄存器状态、指令/加载排程。

兼容性/正确性风险：浮点求和树改变，近零相对误差可能失败；不得降门槛。；两份向量同时存活可能比原1024向量使用更多寄存器。

验证：统一validation_contract，加上原mv双阈值、FP32归约；抵消输入/大有限FP16值；通用fallback。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

### softmax / candidate_id `r2_o0_softmax`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/softmax.py`；SHA256 `230da0bbbff6962102ee4ef5b1c154eb0f43bb729e7f99a0c831c259d27951c8`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/softmax.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/softmax.md`、`Operator/benchmark/softmax_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/softmax.pt`。abs_err<1e-2、有限输入行和误差<1e-2、非负；稳定 FP32 max/exp/sum、half_to_float/out、dim 回退与既有全负无穷 NaN 语义保持。

#### P597-R3-SOFTMAX-O0-ROWS2W2 → Orchestrator Agent0（P1）

两个warp分别并行两行softmax。

base_candidate_id=`r2_o0_softmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_softmax_sm80_row_kernel:448–470、softmax_out:473–574`。

单变量/明确设计：每CTA两行、每行一个warp的映射。固定配置：`{"tile":[2,1024],"grid":[512],"num_warps":2,"num_stages":1}`。

文档来源：`Utilization.md`（Solution 4、6：行并行与资源配置）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Memory/reduction.md`（优化一、四：单次读取，归约中间值留在寄存器；保留 FP32 算术。）

排重与选择依据：R2 [2,1024]/4warps为3.55328 µs；当前1row/1warp为3.27680。这里把两个已知布局用两warp比较，未复跑旧4warp二维核。

1. 复制 r2_o0_softmax；在原 exact guard 中启用新 [2,1024] fast 核，rows=pid*2+arange(2)，grid512、2warps/1stage。
2. 单次读取两行升FP32；沿axis1逐行max，m=-inf时置0，再exp、sum、除法和按out dtype写回；不跨行归约、不加serial行循环。
3. 保持out resize/dtype/device guard、half_to_float、特殊值和通用/backward代码；新核仅替换原exact branch。
4. 检查layout是否实际使两行各占一个warp；原阈值和两行差异/全-inf/NaN/half_to_float/out通过后独立测。

预期影响指标（待验证）：graph median/P95；CTA1024→512、实际warp行映射、shared/registers/spills。

兼容性/正确性风险：Triton可能在列轴分配两warp而未按预期分行，须记录实际布局；不能为达到布局私改计划。；CTA减半可能减少可隐藏延迟的并发。

验证：统一validation_contract，加上原softmax smoke；两行迥异输入防混行；target half_to_float与out；特殊值用equal_nan比较。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-SOFTMAX-O1-PERSIST432W1 → Orchestrator Agent1（P2）

保留单warp算法，432个CTA循环分发行。

base_candidate_id=`r2_o0_softmax`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_softmax_sm80_row_kernel:448–470、softmax_out:473–574`。

单变量/明确设计：单warp行核的持久行调度。固定配置：`{"BLOCK_N":1024,"grid":[432],"num_warps":1,"num_stages":1,"row_loop":"range(pid,1024,432)"}`。

文档来源：`Utilization.md`（Solution 1、4：循环调度及负载；新点须实测）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）

排重与选择依据：R2持久216CTA/4warps为5.84704 µs；当前最佳1warp改变每CTA资源，本项432CTA/1warp是新调度点，不重跑216/4。

1. 复制同一winner，新fast核for row in range(program_id(0),M,432)，grid432、1warp/1stage；每次只持有一行。
2. 原FP32 load→max→全-inf置0→exp→sum→div→store顺序不变；每次从当前input读，无跨CTA状态或跨调用缓存。
3. 前160个CTA处理3行，其余272个处理2行，合计1024；原guard、out/half_to_float和backward保持。
4. 核对全部行恰覆盖与循环资源；原断言、最后1023行和特殊值检查后测完整调用，不以少CTA推断提速。

预期影响指标（待验证）：graph median/P95；CTA数量与循环开销、registers/spills；全部行覆盖。

兼容性/正确性风险：行内串行复用可能放大max-exp-sum依赖，复现持久调度负收益；432只是明确固定试点。

验证：统一validation_contract，加上原softmax所有用例；各行不同值与边界行；无输入结果缓存。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

### topk / candidate_id `r2_o0_topk`

current_source（完整文件）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/winners/topk.py`；SHA256 `e96ce7a56ca1dfd8e3cc54721fb2ca8581249dd1fd76a19acb255f8428ada40d`。origin：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/topk.py`，已验证逐字节一致。

接口/原断言：`Operator/intro/topk.md`、`Operator/benchmark/topk_benchmark.py`；输入：`Experiment/PASI-597/baseline/data/topk.pt`。保持精确值多重集合、索引唯一且范围合法、exact gather 和排序；覆盖重复值/全零/负值/NaN/inf/k=0/smallest/unsorted；不要求 tie 索引与 torch 完全一致，保持合法唯一索引。

#### P597-R3-TOPK-O0-MERGEU32SLOT → Orchestrator Agent0（P1）

最终merge以32位候选槽key替代64位全局key。

base_candidate_id=`r2_o0_topk`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_topk_sm80_local_kernel:28–68、_topk_sm80_merge_kernel:72–93、topk:96–176`。

单变量/明确设计：跨阶段候选表示/merge比较宽度。固定配置：`{"local_BLOCK":4096,"local_grid":[256],"local_warps":4,"merge_BLOCK":4096,"merge_warps":8,"scratch_keys":[256,10],"scratch_indices":[256,10],"scratch_dtype":"uint32 key + int32 global_index","num_stages":1}`。

文档来源：`Compute.md`（Solution 1、5：适配整数比较宽度与依赖链）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Compute/reduction.md`（优化一、二、六：保持单位元、FP32 和唯一索引；不采用文档的容差放宽建议。）

排重与选择依据：R2只缩窄local key；本项保持当前local选择、缩窄merge比较并使用显式索引映射，是新表示方案，不重跑慢head merge。

1. 复制 r2_o0_topk；local 内32位key、10次唯一max、BLOCK4096/256CTA/4warps保持，完整fp16值序含NaN/inf/±0不改。
2. 每次local选中后计算slot=block*10+rank（0..2559），存 key32=(1<<28)|(best_value_key<<12)|(4095-slot) 到uint32 scratch_keys[256,10]，同时存解出的真实global_index到int32 scratch_indices[256,10]。两个scratch每调用完整写入。
3. merge仍一CTA/8warps、BLOCK4096，padding为0；10轮 tl.max 对uint32 key做比较，只将keys==best的唯一槽置0。slot=4095-(best&4095)，从scratch_indices[slot]取真实索引并检查其合法范围，再gather原input值、写int64 indices。
4. 保持全序：value_key相等时小slot先出；跨块小block即小global_index，同块局部列表的同值按小global_index排。因此不依赖值分布，局部top10裁剪仍精确；有效key非0，含全-inf时不会与padding混淆。
5. 保持local/merge原grid、warps和stage，scratch合计仍20480字节；保存无int64比较的实际IR/PTX、资源和完整两核计时。
6. 原精确topk用例必须全过；额外全部10个最大值在同一局部块、跨块同值、全NaN/全-inf/±0，检查唯一索引、exact gather/多重集合及sorted。

预期影响指标（待验证）：完整两核graph median/P95；merge比较由int64→uint32、merge读取key字节减半（另有10次index读取）；local编码指令/资源；总scratch字节不变。

兼容性/正确性风险：slot与global_index不能混淆；取值必须从真实input按global_index读取。；单CTA merge占比未知；额外索引依赖读取可能抵消窄比较收益。

验证：统一validation_contract，加上原topk全部精确检查；索引范围/unique/exact gather/精确值多重集合/排序；tie索引不要求等于torch。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

#### P597-R3-TOPK-O1-LOCAL2048 → Orchestrator Agent1（P2）

两阶段topk的局部块减半至2048。

base_candidate_id=`r2_o0_topk`；source=本算子上述current_source；bottleneck=`insufficient_data`，Utilization为低置信度主假设。目标：`_topk_sm80_local_kernel:28–68、topk:96–176`。

单变量/明确设计：local BLOCK4096→2048（仍两kernel）。固定配置：`{"local_BLOCK":2048,"local_grid":[512],"local_warps":4,"local_index_mask":4095,"local_valid_bit":268435456,"merge_CANDIDATES":5120,"merge_BLOCK":8192,"merge_warps":8,"scratch":[512,10],"num_stages":1}`。

文档来源：`Utilization.md`（Solution 4：并行粒度和尾部负载）；`Optimization/Utilization/reduction.md`（优化一、二、三：比较行内归约布局和并行粒度，保持每个真实元素参与计算。）；`Optimization/Memory/reduction.md`（优化一、四：单次读取，归约中间值留在寄存器；保留 FP32 算术。）

排重与选择依据：R2测过1024块+middle的三kernel（29.15328 µs）；本项2048块+两kernel并保留当前localU32，是不同粒度/拓扑。

1. 复制同一winner，仅缩local块为2048、grid512；保留uint32 local value_key<<12与4095-local_id编码，12位足以覆盖0..2047，不缩shift或valid位。
2. global_index=block*2048+best_local_id；local仍10轮唯一max，向scratch[512,10]写原int64 full_key；4warps/1stage保持。
3. final merge沿用原int64 decode/gather逻辑，CANDIDATES5120、BLOCK8192，1CTA/8warps/1stage；不新增middle kernel。
4. scratch40960字节每次新建写全；局部top10的集合裁剪证明不变，全局top10不会丢失。核对所有原input被唯一local块覆盖。
5. 原精确topk全部检查通过后测两核总时间并复测；附加跨2048分界及同块10个最大值，记录两个阶段资源。

预期影响指标（待验证）：完整 graph median/P95；local归约长度4096→2048、CTA256→512；final候选2560→5120与scratch字节的反向成本。

兼容性/正确性风险：merge更长可能抵消local并行收益；与全局工作量/计时必须一起报告。；global_index乘数和local key位宽若不同步会造成重复/越界。

验证：统一validation_contract，加上原topk精确检查；2047/2048边界、全重复/NaN/inf、唯一索引与gather。

前置条件：SM80 + Triton 3.8.0；完整当前 winner 与冻结 benchmark 可读取。；沿用原 fast guard；任何新增 fast path 须单独满足其布局、dtype 和输出合法性条件。

回退：撤销本计划差异，恢复 source 指定的完整当前 winner；不改测试/容差，不替换为其它计划。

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

## validation_contract / benchmark契约

- **build**：完整.py由importlib按原benchmark加载；在SM80第一次正常调用触发Triton JIT，无新增C++扩展。Analyze未执行。
- **benchmark**：原Operator/benchmark/<op>_benchmark.py与baseline/source冻结副本一致；保留sections0–4的输入/参考/原断言。沿用runner对section5长sleep/loop的既有替换，不改输入或精度。
- **runner**：Experiment/PASI-597/round2/profile/runner.py
- **smoke**：Experiment/PASI-597/round2/profile/smoke_checks.py
- **suite**：Experiment/PASI-597/baseline/source
- **data**：Experiment/PASI-597/baseline/data
- **run_safety**：命令仅为后续模板，须持有本轮统一GPU测量锁，GPU0独占；所有GPU实测逐进程串行/前台收集，不与当前Profiler重叠。独立输出目录，禁止覆盖round2证据。
- **measurement**：沿用冻结seed20270102、原warmup5+额外20、graph100calls、warmup replay5、3blocks×50samples=150；hot数据不flush。主指标graph median us/call，另列P95/CV/block median/eager/e2e。相同GPU UUID/精度开关/缓存条件。
- **selection**：分别首测/独立复测当前winner与新候选，保留两组原始样本；两次均超出max(2%,2×全部比较CV,独立median漂移)才宣称速度改善。修复者若两次在同噪声内且无新回归，按既有规则优先修复者，不宣称提速。
- **correctness**：原目标及round2/smoke_checks.py全部用例不变；新aminmax必须small_out通过，无豁免。原incumbent仅可单独披露已知缺陷；新候选命令无--known-smoke-failures。topk维持exact多重集合/unique/range/gather/sorted及特殊值检查。
- **kernel_identity**：保存plan/base/source/hash、性能diff与兼容性diff、固定参数、生成IR/PTX/目标资源与真实launch；编译等价标equivalent。只改注释/名称或原样拷贝不能算新优化。未执行项not_run，编译失败明确记录。
- **out_control**：aminmax O0目标核/参数必须原样且真实计时；非目标out的改善另与同源repair-only控制比较，控制组不是第22个候选。其它两个方案各自也要通过全部out检查。

后续runner的完整argv模板与环境保存在plans.json的validation_contract.command_template/environment；本任务未执行。相对路径从共享仓库根解析。每轮首测/复测用不同output-dir。原始baseline输入/断言不变；后续允许新增检查，但不能替换、削弱现有用例。

## rejected_options

- **复跑abs持久216CTA、输入.cg、BLOCK4096、2warps、store.cs**：R1持久/输入.cg慢；R2其余在噪声内或无稳定胜出。本轮改2048/1warp/packed64三个新变量。 证据：round1: r1_o1_abs=3.96288,r1_o2_abs=4.20864 µs；round2: r2_o0_abs=3.44064,r2_o1_abs=3.38944,r2_o2_abs=3.39968 µs
- **复跑aminmax BM4/BM32/8warps/FP16 compare或BM8 tuple**：对应原配置已慢；本轮仅当前BM16新2warp/tuple与保留最佳目标的outdirect。BM16 tuple明确为布局交互假设。 证据：R1 BM4=2.90816,BM8 tuple=2.62144；R2 BM32=3.10272,8warp repair=2.56000,half compare repair=2.71360 µs
- **仅改aminmax测试或让所有接口修复者更换较慢目标参数**：small_out是已知真实API缺陷，不能改测试/阈值或豁免新候选。O0保留已测最优no-out配置；修复与性能分开。
- **旧PQ conv BK64/CO16及同一implicit/NCHW conv**：旧布局方案已慢；QPBK64是当前QP供数布局上的新实验，SPATIAL16改变空间轴，未重跑旧CO16。 证据：R1 implicit=41.19552,NCHW=30.14656；R2 oldPQ BK64=16.19968,CO16=18.48320 µs
- **旧mm split-K/SIMT/BN16-BK32/static-unroll5**：K160新增launch与原方案已慢；本轮tail32/2warps/转置dot分别从当前BK64开始。 证据：R1 split-K=3.47136,SIMT=3.74784；R2 BN16=3.22560,unroll5=2.88768 µs
- **mv四行K256循环/跨CTA split-K/vec .ca+evict_last**：前两者已慢；最后者在SM80 PTXAS报修饰符不兼容。禁止重复失败组合。本轮A.cg无eviction hint，1row2warp与lane内512pair是新方案。 证据：R1 split-K=2.96960,ILP4=2.20160 µs；R2 r2_o2_mv: Modifier .evict_last cannot be combined with .ca
- **相同softmax四行/rowpair、216CTA4warp、两行4warp**：原配置已慢；新两行2warp/432CTA1warp是基于当前单warp胜者的新调度点，另有行内512分解。 证据：R1 tile4=3.79904,pair4=4.61824；R2 persist216/4=5.84704,rows2/4=3.55328 µs
- **topk原int64 full-sort、八kernel radix、1024三层、head merge**：已测较慢；本轮mergeU32slot、2048两阶段与local8warp从当前localU32出发。 证据：R1 fullsort=127.00672,radix=41.96352；R2 tree1024=29.15328,headmerge=24.85248 µs
- **重复topk索引/按相等value一次删除全部/只选每块一个最大值**：违反唯一有效索引/精确值多重集合；全局前10可能全部来自同块，必须保留每块top10及唯一key。
- **RVV/raw/smt/TCM/SpacemiT pack与K3 grid上限**：本机是CUDA SM80；只迁移文档通用原理，不复制另一架构指令、旧编译器bug限制或性能结论。
- **SM90 TMA/cluster/warpgroup、多GPU切分**：A100 SM80不支持对应机制，原benchmark为单GPU0；双卡不授权改变设备/通信契约。
- **FP16求和、TF32/FP8近似、移除softmax稳定max或按已知随机范围剪裁**：违反FP32累加/数值稳定和真实通用输入语义；不以文档容差建议修改原门槛。
- **缓存输入结果/patch或融合benchmark外相邻算子**：调用必须基于当前真实输入，独立算子没有可合法假定的上下游融合边界。

## orchestrator_input

三个Orchestrator各领取七份计划，每份以本报告/JSON的operator_inputs指定完整winner为起点。建议每个Orchestrator按abs+aminmax、mm+mv+conv2d、softmax+topk三组隔离worker实现，GPU验证统一串行。Analyze未创建worker或唤醒任何角色，Conductor负责派发。

|Orchestrator|选定plans|
|---|---|
|Agent0|`P597-R3-ABS-O0-BLOCK2048`、`P597-R3-AMINMAX-O0-OUTDIRECT`、`P597-R3-CONV2D-O0-PATCHP256`、`P597-R3-MM-O0-TAIL32`、`P597-R3-MV-O0-WARPS2`、`P597-R3-SOFTMAX-O0-ROWS2W2`、`P597-R3-TOPK-O0-MERGEU32SLOT`|
|Agent1|`P597-R3-ABS-O1-WARP1`、`P597-R3-AMINMAX-O1-WARPS2`、`P597-R3-CONV2D-O1-QPBK64`、`P597-R3-MM-O1-WARPS2`、`P597-R3-MV-O1-PAIRHALVES`、`P597-R3-SOFTMAX-O1-PERSIST432W1`、`P597-R3-TOPK-O1-LOCAL2048`|
|Agent2|`P597-R3-ABS-O2-PACKED64`、`P597-R3-AMINMAX-O2-PAIRBM16`、`P597-R3-CONV2D-O2-SPATIAL16`、`P597-R3-MM-O2-TRANSPOSEDOT`、`P597-R3-MV-O2-MATCG`、`P597-R3-SOFTMAX-O2-HALVES512`、`P597-R3-TOPK-O2-LOCALWARPS8`|

候选输出：`Experiment/PASI-597/round3/orchN/candidates/<operator>.py`、`Experiment/PASI-597/round3/orchN/manifest.json`；manifest包含plan/base/source/hash、固定参数、性能diff、兼容性diff与验证/计时状态，未运行项not_run。共享根、完整代码引用、不可变约束与benchmark契约均在JSON的orchestrator_input。

Conductor静态复核后写`round3/analyze/released.json`才执行。Analyze发布本次唯一结果评论后冻结plans.json/report.md，不继续修改输入。

## 发布前静态校验

已在生成两个最终共享文件前完成：21个唯一plan/candidate_id、每算子3份/每Orchestrator7份、每计划3–8条步骤、目标函数AST定位、文档路径、7份当前winner/origin/Judge哈希、7份原benchmark与冻结副本字节一致、7份冻结输入hash、覆盖范围/编码位容量算术校验及全部输入未变化核对。完整输入SHA清单在plans.json.input_sha256。

这些检查不构成GPU正确性或性能证据；新候选都尚未实现/运行，实施方仍须真实JIT、原断言、smoke与同源独立测量。无benchmark执行、无Kope-mem访问/记录、无Iteration旧实现读取、无提交/推送/PR、无附件重试。
