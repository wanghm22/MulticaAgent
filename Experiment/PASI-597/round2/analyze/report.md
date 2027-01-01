status: **ok**

PASI-606 / PASI-597，第2/3轮。21个独立候选计划：7个算子×Orchestrator Agent0/1/2，每个Agent7份。Analyze未改算子、未JIT、未跑benchmark；下述实施与验证均是后续执行要求。

`bottleneck: insufficient_data`；`confidence: low`。Judge交接允许在硬件计数器缺失时读当前源码继续；ERR_NVGPUCTRPERM使实际DRAM流量、occupancy、SM/tensor/SFU利用率与stall不可确认。所有瓶颈方向和预期影响均为待验证假设，不是性能结论。

本报告与 `plans.json` 同源生成；JSON的 `plans` 数组是规范的 optimization_plan[]。共享根目录下的相对路径加下面仓库根可定位；源码完整引用和SHA256见各operator输入及JSON。共享文件供Conductor读取，不是已上传给用户的附件。

## 输入、平台与证据边界

- 共享仓库根：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。
- 本任务专属checkout：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-606-6c55b247b4cc/workdir/MulticaAgent`；本轮按任务要求将产物写入共享仓库。
- 已读本任务AGENTS.md中的Analyze身份；未将共享父任务身份作为本任务角色。
- Judge：`Experiment/PASI-597/round2/judge-handoff.md`。
- 正式Judge文件在生成时：`Experiment/PASI-597/round2/judge/report.md`、`Experiment/PASI-597/round2/judge/judgements.json`
- 性能：`round1/profile/report.md`、`results.json`、`winners.json`、`target-compiler-metadata.json`，均位于 `Experiment/PASI-597/`；完整输入哈希在JSON。
- 正确性：已读 `round1/profile/smoke_checks.py`、results逐用例记录及 `known-smoke-failures.json`。当前七个目标断言均通过，aminmax额外small_out仍失败；其它smoke无已知回归。
- 历史排重只读本实验round1的plans与性能记录，不读Iteration旧优化实现。
- 已读 Compute.md / Memory.md / Utilization.md 及计划所列Optimization例子；文档的K3专属指令、grid限制和容差调整不适用于本次CUDA契约。
- 现有证据环境：GPU0 A100 80GB PCIe，SM80/108SM/40MiB L2；torch2.14.1+cu126、Triton3.8.0、FlagGems5.5.0、Python3.10.12。双卡硬件不改变原单GPU0benchmark。

|operator|candidate_id / 本轮base_candidate_id|graph median / repeat µs|Judge主假设（未确认）|源码热点假设（低置信度）|
|---|---|---:|---|---|
|abs|`r1_o0_abs`|3.38944 / 3.38944|Memory|1024 个 CTA 各搬 1024 个 fp32，算术仅 abs；假设 CTA 粒度、warp 分配或输出缓存策略还有余量。热地址 graph 的逻辑吞吐不能证明 DRAM 饱和。|
|aminmax|`r1_o1_aminmax`|2.50880 / 2.50880|Utilization|BM16×256 单次读、两棵 NaN 传播归约树，256 CTA；假设行块、warp 分配或比较值存活宽度限制有效吞吐。未测 occupancy，不能将 32 registers/thread 称为寄存器瓶颈。|
|conv2d|`r1_o1_conv2d`|18.56512 / 18.56512|Utilization|两核：1152 CTA 生成 patch[2048,576]，128 CTA 做 18 次 BK32 dot；假设 NCHW 读入重排、K 循环开销或 GEMM tile 并发限制总时间。没有每核分项计时，不断言哪个核占主导。|
|mm|`r1_o0_mm`|3.08224 / 3.08224|Utilization|M=15，仅 32 CTA，各执行 5 个 BK32 Tensor Core dot；假设输出 tile 并发、K 循环/访存流水影响短核效率。不能仅由 CTA 数确认动态 SM 利用率。|
|mv|`r1_o0_mv`|2.08896 / 2.08896|Utilization|160 CTA，一行 1024 点 fp32 product/sum；假设 warp 间归约通信、vec 重读或 CTA 粒度可优化。2.08896 us 已很短，改善可能处于噪声内。|
|softmax|`r1_o0_softmax`|3.64544 / 3.64544|Memory|1024 CTA，每行 max→exp→sum→div 全程 fp32，无中间 tensor；假设 warp 配置、CTA 调度和两行共享调度影响效率。无 SFU/stall 计数器，不确认 exp 瓶颈。|
|topk|`r1_o0_topk`|27.06432 / 27.06432|Utilization|局部 256 CTA 各做十次 4096 长 int64 max；最终单 CTA 对 pad4096 候选做十次 max。局部 96 registers/thread、无 spill；假设键宽、归约范围与最终单 CTA 关键路径有优化余量。|

七个独立复测的median与首测恰好相同是已有报告事实，不由此推断零噪声；完整CV/P95/block分布保存在results。abs逻辑8MiB与其它逻辑I/O除以graph时间得到的是热负载有效吞吐，不是实测DRAM带宽。

正式Judge补充：首测smoke回归门控与两次原目标断言通过（aminmax已知small_out仍失败），不宣称独立复测重新执行smoke；profile/report.md中尚需收集元数据的句子是陈旧说明，采用结构化collected记录。conv2d的patch至少另有4718592字节写读，topk逻辑I/O漏计scratch；这些仍非实测DRAM流量。Judge主假设是Memory(abs/softmax)、Utilization(其余五项)，均未确认；各计划可验证邻近替代假设。

## 不可变约束与兼容性修复

- 七个算子的每个计划均从本文件 operator_inputs 指向的同一个 round1 winner 完整文件复制；不从 Operator/code 或另一 r2 候选起步。保留非目标形状/stride/dtype 与 lazy view 的正确 fallback；fast guard 仅依元数据，SM80、同 device 等现有检查不能被削弱。
- 保持 API、dtype、out/in-place、dim/keepdim、Conv2d ctx/反向语义；不缓存输入/weight/patch/选择结果，不硬编码结果，不忽略元素，不使用数据分布假设，不放宽任何阈值。scratch 每次调用分配并在本调用完整写入，全部 kernel/复制计入同一次调用。
- 当前只有编译器资源元数据与计时；bottleneck 为 insufficient_data，各方案是低置信度假设，不宣称已加速。静态 registers/shared/spills 不是动态 occupancy/stall/DRAM 计数器。
- Analyze 本轮只读源码和现有证据并写计划，不实现 GPU 代码、不调用 JIT、不跑 benchmark。下述验证与测量由后续 Orchestrator/Profiler 前台完成；三组 worker 的建议由 Conductor 派发，本任务不联系或唤醒其他角色。
- 不读 Iteration 旧优化代码、不调用 Kope-mem、不读其目录/卡片/SQLite/历史经验库、不记忆写入；不提交、推送、PR 或上传附件。

### AM-OUT-R2（三个aminmax计划共同要求）

winner aminmax.py:358-360 将已是最终 rank 的用户 out 再按原 dim squeeze，small_out 的 [7] 对 dim=1 报 Dimension out of range；generic flat stores 也不能直接写任意 strided out。

1. 在 dim_compress 前保存原始 shape 与规范化归约维度，推导 keepdim_shape 和最终 expected_shape；给定 out 时校验 (min,max)、dtype/device，并保持正确形状的用户 view strides 和返回对象身份。
2. generic 指定 dim 的 out 路径使用 dense keepdim_shape 临时 min/max 完成原归约；仅 squeeze 这个临时结果的原归约维度，再 copy_ 到已是 expected_shape 的原 out；不再对低 rank 用户 out 调用原 dim squeeze。空 out 按 expected_shape resize，其他需 resize 情况按 torch.aminmax 的合法 resize 语义处理；已正确形状的 strided out 不 resize。
3. dim=None out 也按原 shape/keepdim 推导最终形状，dense 临时标量/全 singleton 结果再 copy_ 到用户 view；保留无 out 的正常路径。exact target 的已有连续 fast out 可继续直接写；非连续 out 统一走 dense 结果 copy_，避免 flat store 破坏 view。
4. 三份候选均独立应用同一修复，提交物明确列出 compatibility_diff 与 performance_diff。保留未改测试 small_out 并要求通过；不得沿用 known-smoke-failures 将该失败作为本轮允许项。

验证：原 small_out: fp16 [7,33],dim=1,keepdim=False,out 两个[7]；另测 dim=0/-1、keepdim True/False、dim=None、空 out、正确最终形状的 strided views 和 target 形状 out。核对 shape/dtype/device、返回对象和 data_ptr、view 未选中位置哨兵、min/max 值；目标原阈值不变。

对比必须从同一个未修改winner出发，每份候选分别含同一兼容性修复与自己的性能变量；不串接其它候选。本轮无out目标与out兼容性结果分别报告。

## 当前算子完整引用与benchmark契约

### abs

candidate_id / base_candidate_id: `r1_o0_abs`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/abs.py`（已逐行读完整78行）；SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`。

热点：`_abs_cuda_flat_kernel:36-40`；`_launch_cuda_flat:56-60`；`abs/abs_:63-78`。

契约：abs(inp) / abs_(inp); fp32 [1024,1024] stride[1024,1]; uniform[-10,10]; abs error<1e-5 且 relative<1e-4 (denom clamp 1e-8)。abs_ 返回同一输入并原地写入；complex promotion/整数/其他形状保留原 fallback。

原说明与benchmark：`Operator/intro/abs.md`、`Operator/benchmark/abs_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/abs_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.abs.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_abs_cuda_flat_kernel`|18|0|0|4/1|

### aminmax

candidate_id / base_candidate_id: `r1_o1_aminmax`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/aminmax.py`（已逐行读完整365行）；SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`。

热点：`_aminmax_bm16_kernel:189-206`；`_bm16_outputs:225-248`；`aminmax fast dispatch:299-308`；`generic out allocation/squeeze:313-365`；`dim=None out handling:263-297`。

契约：aminmax(x,dim=1,keepdim=False,out=None); fp16 [4096,256] stride[256,1]; uniform[-1,1]; 输出两个[4096]，各 abs error<1e-2 且 min<=max。dim/keepdim/out 形状、dtype、device 和写入语义必须正确；本轮 small_out 必须修复。

原说明与benchmark：`Operator/intro/aminmax.md`、`Operator/benchmark/aminmax_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/aminmax_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.aminmax.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_aminmax_bm16_kernel`|32|32|0|4/3|

### conv2d

candidate_id / base_candidate_id: `r1_o1_conv2d`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/conv2d.py`（已逐行读完整780行）；SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`。

热点：`_conv2d_im2col_kernel:354-367`；`_conv2d_patch_gemm_kernel:371-395`；`Conv2d.forward fast guard/launch:503-546`。

契约：conv2d(x,weight,bias,(1,1),(1,1),(1,1),1); fp16 x[2,64,32,32],w[64,64,3,3],b[64]，NCHW 连续；输入/权重[-1,1]，bias[-.1,.1]；输出[2,64,32,32]；所有元素 |err|<=1e-2+1e-2*|ref|。

原说明与benchmark：`Operator/intro/conv2d.md`、`Operator/benchmark/conv2d_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/conv2d_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.conv2d.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_conv2d_im2col_kernel`|31|0|0|4/2|
|`_conv2d_patch_gemm_kernel`|40|4096|0|4/2|

### mm

candidate_id / base_candidate_id: `r1_o0_mm`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mm.py`（已逐行读完整698行）；SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`。

热点：`_mm_o0_smalltile_kernel:578-604`；`_mm_o0_smalltile:622-628`；`mm/mm_out:631-687`。

契约：mm(a,b) / mm_out(a,b,out=...); fp16 a[15,160],b[160,1024] 连续；uniform[-1,1]；输出[15,1024]；abs error<1e-2 且 relative<1e-2 (clamp1e-3)。保持 fp32 dot 累加、最终一次 fp16 cast；保留 dtype promotion、SYRK/streamK/general fallback。

原说明与benchmark：`Operator/intro/mm.md`、`Operator/benchmark/mm_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/mm_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.mm.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_mm_o0_smalltile_kernel`|32|3072|0|4/2|

### mv

candidate_id / base_candidate_id: `r1_o0_mv`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mv.py`（已逐行读完整120行）；SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`。

热点：`_mv_o0_row_kernel:73-79`；`_mv_o0_row_scenario:82-92`；`mv fast launch:101-107`。

契约：mv(mat,vec); fp16 mat[160,1024],vec[1024] 连续；uniform[-1,1]；输出[160]；abs error<1 且 relative<1e-2 (clamp1e-3)。所有 1024 项参与 fp32 product/sum，最后转输入 dtype。

原说明与benchmark：`Operator/intro/mv.md`、`Operator/benchmark/mv_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/mv_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.mv.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_mv_o0_row_kernel`|21|16|0|4/1|

### softmax

candidate_id / base_candidate_id: `r1_o0_softmax`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/softmax.py`（已逐行读完整639行）；SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`。

热点：`_softmax_sm80_row_kernel:448-470`；`softmax_out fast guard/launch:511-539`。

契约：softmax(x,-1,half_to_float=False) / softmax_out(...); fp16 [1024,1024] 连续；uniform[-1,1]；输出同形；abs error<1e-2、行和误差<1e-2、非负。保留稳定 max subtraction、fp32 exp/sum、half_to_float/out dtype、NaN/inf 行与反向。

原说明与benchmark：`Operator/intro/softmax.md`、`Operator/benchmark/softmax_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/softmax_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.softmax.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_softmax_sm80_row_kernel`|22|16|0|4/1|

### topk

candidate_id / base_candidate_id: `r1_o0_topk`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/topk.py`（已逐行读完整162行）；SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`。

热点：`_topk_sm80_local_kernel:28-54`；`_topk_sm80_merge_kernel:58-79`；`topk fast guard/scratch/launch:111-160`。

契约：topk(x,10,-1,True,True); fp16 [1048576] 连续；uniform[-1,1]；输出 fp16 values[10] 和 int64 indices[10]。原值/gather/multiset abs error<1e-2 仍执行，另执行精确值多重集合、唯一合法索引、精确 gather、排序和 NaN/inf smoke；不依赖随机值分布。

原说明与benchmark：`Operator/intro/topk.md`、`Operator/benchmark/topk_benchmark.py`；冻结副本 `Experiment/PASI-597/baseline/source/Operator/benchmark/topk_benchmark.py`，内容一致。输入完整记录与哈希见JSON `operator_inputs.topk.frozen_input`。

|kernel|registers/thread|shared bytes|spills|warps/stages|
|---|---:|---:|---:|---|
|`_topk_sm80_local_kernel`|96|32|0|4/1|
|`_topk_sm80_merge_kernel`|48|64|0|8/1|

## optimization_plan[]

每项source/base与上节同名算子一致；没有省略对当前完整源码的引用。固定配置先独立实现，额外调参须另存变体。

共同前置条件：同一SM80、冻结输入和现有Triton3.8.0/torch/FlagGems构建环境；原fast guard与fallback生效。计划引用的current_source及全部文档已存在且hash已核验。

共同回退方式：非fast guard继续当前winner通用分支。构建/正确性失败或两次独立比较未超噪声界时不提升，保留winner；aminmax out修复独立保留并报告兼容性差异。 每项以prerequisites_ref/fallback_ref引用此契约，不重复复制。

### abs：三份独立候选

#### P597-R2-ABS-O0-BLOCK4096 — 扩大单 CTA 的扁平搬运块

Orchestrator Agent0；candidate `r2_o0_abs`；base `r1_o0_abs`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/abs.py`；SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_abs_cuda_flat_kernel:36-40`；`_launch_cuda_flat:56-60`；`abs/abs_:63-78`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/elementwise-fusec.md`、`Optimization/Utilization/elementwise-fused.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK": 4096, "grid": [256], "num_warps": 4, "num_stages": 1, "load": ".ca", "store": ".wb"}`。

实施步骤：

1. 复制 winner 完整文件；将 fast launch 的固定 BLOCK 从1024改4096，grid 从1024改为 cdiv(1048576,4096)=256，kernel 仍用 pid*BLOCK+arange(BLOCK)。
2. 保持一次 load/abs/store、.ca/.wb、4 warps/1 stage 与边界 mask；所有元素恰由一个 CTA 写入，abs 与 abs_ 仍共用该 launch。
3. 记录编译后的向量 load/store 宽度、registers/spills 和256 CTA 的真实 launch；不添加持久循环或 cache policy 改动。
4. 按 validation_contract 与 abs_ 额外验证独立测目标，比较总 graph median/P95 与原 winner。

预期影响指标（待测）：CTA 数1024→256（静态）；向量内存指令数/宽度、registers/spills；目标 graph median/P95。

风险：单 CTA 元素增加可能升高寄存器压力或减少并发；热数据并不保证更大块更快。；上一轮216 CTA grid-stride 循环为3.96288us，本方案是无循环的单4096块，不能复用那份失败实现。

验证：遵循下节validation_contract；exact target abs_ 返回原对象并覆盖全部元素；正负零/inf/NaN 与普通 abs 的语义一致。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-ABS-O1-WARPS2 — 仅缩小扁平核 warp 数

Orchestrator Agent1；candidate `r2_o1_abs`；base `r1_o0_abs`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/abs.py`；SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_abs_cuda_flat_kernel:36-40`；`_launch_cuda_flat:56-60`；`abs/abs_:63-78`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/elementwise-fusec.md`、`Optimization/Utilization/elementwise-fused.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK": 1024, "grid": [1024], "num_warps": 2, "num_stages": 1, "load": ".ca", "store": ".wb"}`。

实施步骤：

1. 复制 winner；保持 BLOCK1024、grid1024 和完整 kernel 算术/缓存修饰符，只把 fast launch 的 num_warps=4 改为2。
2. abs 与 abs_ 沿用原 fast guard、输出分配/原地指针；不同时改 tile 或增加循环。
3. 保存编译资源与生成指令，核对2 warps 确实生效且没有 spill；若编译结果等价则如实标记无独立效果。
4. 用相同目标和 out-of-place/in-place 检查后，由后续独立计时比较 warp 分配的影响。

预期影响指标（待测）：每 CTA 线程128→64（静态）；registers/shared/spills、内存指令宽度；目标 graph median/P95。

风险：每线程工作增加，较少 warp 可能隐藏不了 L2 延迟；较小 CTA 不等于更高 achieved occupancy。

验证：遵循下节validation_contract；检查 target 与非连续/其他 dtype fallback、abs_ 输入存储身份和无漏写。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-ABS-O2-STORECS — 仅改变输出写缓存策略

Orchestrator Agent2；candidate `r2_o2_abs`；base `r1_o0_abs`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/abs.py`；SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_abs_cuda_flat_kernel:36-40`；`_launch_cuda_flat:56-60`；`abs/abs_:63-78`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/elementwise-fusec.md`、`Optimization/Utilization/elementwise-fused.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK": 1024, "grid": [1024], "num_warps": 4, "num_stages": 1, "load": ".ca", "store": ".cs"}`。

实施步骤：

1. 复制 winner；仅将 _abs_cuda_flat_kernel 的 tl.store cache_modifier 从 .wb 改为 .cs（CUDA streaming store），其余 launch/load/算术不变。
2. abs 与 abs_ 共用新核；不能添加 .cg 输入 load、flush、预取或跨调用输出复用。
3. 在 SM80 编译元数据/生成 PTX 中确认 store modifier 发生变化；若后端拒绝或未产生差别，报告 rejected/equivalent，不暗中换其它方案。
4. 执行同一 frozen hot-graph 比较并检查 abs_ 的读后写；单列该缓存策略在热重复负载可能变慢的结果。

预期影响指标（待测）：实际 store 指令缓存修饰符；总逻辑字节保持8388608/call；目标 graph median/P95。

风险：.cs 可能破坏热地址输出复用、尤其 abs_ 下次读取；只能实测验证，优先级较低。；上一轮 .cg 输入 load 为4.20864us，故不重试；此处仅改变输出 store。

验证：遵循下节validation_contract；含abs_多次调用、不同新输入调用与原fallback；结果不得依赖首次输出内容。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### aminmax：三份独立候选

#### P597-R2-AMINMAX-O0-BM32 — 更大行块摊薄短行归约调度

Orchestrator Agent0；candidate `r2_o0_aminmax`；base `r1_o1_aminmax`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/aminmax.py`；SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_aminmax_bm16_kernel:189-206`；`_bm16_outputs:225-248`；`aminmax fast dispatch:299-308`；`generic out allocation/squeeze:313-365`；`dim=None out handling:263-297`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK_M": 32, "BLOCK_N": 256, "grid": [128], "num_warps": 4, "num_stages": 3}`。

实施步骤：

1. 复制同一 r1_o1_aminmax 并独立执行 AM-OUT-R2 兼容性修复，保留修复与性能差异的独立记录。
2. 只在 SM80 exact target 的 _aminmax_bm16_kernel launch 将 BLOCK_M16改32、grid256改128；不改全局 _BLOCK_M 或 dim=None kernels。
3. 保留单 load、fp32、两棵 propagate_nan=ALL 归约、±inf identity、1D 输出、4warps/3stages；可重命名新核避免误导。
4. 核对128 CTA 完整覆盖4096行，收集更大 tile 的 registers/shared/spills；执行未改 small_out 和目标断言。
5. 后续独立测目标无 out 路径；有 out 修复的额外复制单独披露，不能拿兼容性改动解释无 out 目标收益。

预期影响指标（待测）：静态CTA数256→128；每线程registers/spills和shared；目标graph median/P95；small_out由failed→passed。

风险：8192元素tile可能增寄存器/减少驻留，128 CTA 仅略多于108 SM；不是已证实利用率提升。；不能恢复原 BM4 或重复已尝试 BM8 tuple reduce。

验证：遵循下节validation_contract；执行 compatibility_fixes.AM-OUT-R2.validation

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-AMINMAX-O1-WARPS8 — 固定 BM16 仅增加归约 warp 数

Orchestrator Agent1；candidate `r2_o1_aminmax`；base `r1_o1_aminmax`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/aminmax.py`；SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_aminmax_bm16_kernel:189-206`；`_bm16_outputs:225-248`；`aminmax fast dispatch:299-308`；`generic out allocation/squeeze:313-365`；`dim=None out handling:263-297`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK_M": 16, "BLOCK_N": 256, "grid": [256], "num_warps": 8, "num_stages": 3}`。

实施步骤：

1. 复制同一 winner 并独立应用 AM-OUT-R2，不复用 O0/O2 的修改。
2. 保持 BM16/BN256/grid256 与fp32两棵 NaN 传播树，仅将 exact-target num_warps4改8；全局fallback配置不变。
3. 检查 compiler metadata 的8warp配置、registers/shared/spills 与归约指令；不可将静态资源变化当作实测 occupancy。
4. 先通过原目标、未改small_out及额外out语义检查，再按相同协议独立测完整调用。

预期影响指标（待测）：每CTA线程128→256（静态）；registers/shared/spills、归约通信结构；目标graph median/P95；small_out通过。

风险：更多warp可能增加跨warp通信与共享内存使用，线程数加倍也可能降低同时驻留。；修复不能被 known-smoke-failures 继续豁免；无out目标应仍走原单核。

验证：遵循下节validation_contract；执行 compatibility_fixes.AM-OUT-R2.validation

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-AMINMAX-O2-HALFCOMPARE — 仅保持 fp16 比较数据的原宽度

Orchestrator Agent2；candidate `r2_o2_aminmax`；base `r1_o1_aminmax`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/aminmax.py`；SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_aminmax_bm16_kernel:189-206`；`_bm16_outputs:225-248`；`aminmax fast dispatch:299-308`；`generic out allocation/squeeze:313-365`；`dim=None out handling:263-297`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`、`Compute.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK_M": 16, "BLOCK_N": 256, "grid": [256], "num_warps": 4, "num_stages": 3, "comparison_values": "fp16 exact inputs; no arithmetic accumulation"}`。

实施步骤：

1. 复制同一 winner 并独立应用 AM-OUT-R2；仅改 dtype 已严格限定fp16的 SM80 fast kernel，generic/global分支不变。
2. 移除 fast load 后的 .to(tl.float32)，并将 min/max 的±inf identity显式构造成tl.float16，避免tl.where隐式重新提升；输出继续fp16。
3. 两棵 combine 仍使用 propagate_nan=ALL 的 minimum/maximum，BM16/BN256、grid256、4warps/3stages不变；只比较原fp16输入值，不做fp16求和/近似转换。
4. 检查 IR/PTX 是否仍被提升为fp32，及寄存器/转换指令是否实际减少；若完全等价，报告equivalent。
5. 额外用fp16次正规数、相邻可表示值、±0、NaN、±inf、全负和全相等行核对torch.aminmax，原阈值及AM-OUT-R2全部保持，再独立计时。

预期影响指标（待测）：存活值宽度/类型转换数、registers/spills；目标graph median/P95；特殊值语义与small_out通过。

风险：min/max只从输入中选择，fp16原值比较不丢失额外数值精度；但NaN传播、signed-zero选择及后端lowering必须验证。；编译器可能内部仍用fp32比较，因此不保证资源或延迟变化；不能将此推广到softmax/mm/mv的累加。

验证：遵循下节validation_contract；执行 compatibility_fixes.AM-OUT-R2.validation；对特殊值检查 equal_nan、±0符号与对应torch行为。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### conv2d：三份独立候选

#### P597-R2-CONV2D-O0-PATCHQP — 转置 patch 存储以使 NCHW 空间读取连续

Orchestrator Agent0；candidate `r2_o0_conv2d`；base `r1_o1_conv2d`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/conv2d.py`；SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_conv2d_im2col_kernel:354-367`；`_conv2d_patch_gemm_kernel:371-395`；`Conv2d.forward fast guard/launch:503-546`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"patch_shape": [576, 2048], "producer_tile_qp": [8, 128], "producer_grid": [72, 16], "gemm_BM": 32, "gemm_BN": 32, "gemm_BK": 32, "gemm_grid": [64, 2], "num_warps": 4, "num_stages": 2}`。

实施步骤：

1. 复制 r1_o1_conv2d 完整文件，仅修改已有 exact fast 分支的 patch producer/consumer；保留 Conv2d ctx 保存与整个其它参数 fallback。
2. 每次分配fp16 patch[576,2048]，地址为q*2048+p。新producer以q=pid0*8+arange(8)、p=pid1*128+arange(128)构造[8,128]，grid=(72,16)，4warps/2stages；p维沿NCHW连续空间，仍用batch=p//1024、oh=(p//32)%32、ow=p%32。
3. q保持ci*9+kh*3+kw：ci=q//9、kh=(q//3)%3、kw=q%3；从原x[(batch*64+ci)*1024+(oh+kh-1)*32+ow+kw-1]读取，边界other=0，完整写patch(q,p)，不在调用间缓存。
4. 只将原GEMM的A指针改为Patch+q[None,:]*2048+p[:,None]；BM32/BN32/BK32、18次q循环、原weight顺序、bias和NCHW epilogue完全保留。
5. 验证producer输出与按定义计算的patch、边角输出、batch边界以及原conv数值断言；后续测两核总调用时间，若收集分项时间仅作辅助，不扣除重排。

预期影响指标（待测）：producer/consumer生成load-store合并方式；总patch大小不变；registers/shared/spills；完整两核graph median/P95，可附每核时间。

风险：producer读空间更连续但consumer的K访问变为strided，dot布局转换可能抵消收益；必须测总时间。；这是生产者/消费者一致的单一layout变更；漏改stride将产生错值，patch大小仍为2359296字节。

验证：遵循下节validation_contract；保持原mixed tolerance；覆盖四边/角、batch切换、随机新输入；原small_fp16/no_bias_fp32与反向ctx检查继续通过。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-CONV2D-O1-BK64 — 仅增大 patch GEMM 的 K 分块

Orchestrator Agent1；candidate `r2_o1_conv2d`；base `r1_o1_conv2d`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/conv2d.py`；SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_conv2d_im2col_kernel:354-367`；`_conv2d_patch_gemm_kernel:371-395`；`Conv2d.forward fast guard/launch:503-546`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"patch_shape": [2048, 576], "producer_grid": [1152], "gemm_BM": 32, "gemm_BN": 32, "gemm_BK": 64, "gemm_grid": [64, 2], "num_warps": 4, "num_stages": 2}`。

实施步骤：

1. 复制同一 winner；原_im2col_kernel、patch[2048,576]及1152CTA launch逐条保留。
2. 只把_patch_gemm_kernel的K向量宽度和步长从32改64；for start in range(0,576,64)共9步，BM32/BN32和grid(64,2)不变。
3. A/B tile分别[32,64]、[64,32]，顺序覆盖全部576项，fp32 tl.dot累加、bias、trans(acc) NCHW写回与4warps/2stages不变；576被64整除但保留正确边界语义。
4. 记录9步dot的compiler资源与流水信息；原数值断言和边界/新输入检查通过后独立测两核总时间。

预期影响指标（待测）：静态K迭代18→9；registers/shared/spills；两核总graph median/P95及原mixed tolerance。

风险：更大K tile可能增加shared/registers，且Tensor Core求和分组变化可能改变舍入。；若im2col占主导则GEMM改进不足以改变总时间；没有分项证据前不声称消除了主瓶颈。

验证：遵循下节validation_contract；额外检查近零输出、边角和bias累加只发生一次；其它dtype/stride/参数原fallback与ctx保存不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-CONV2D-O2-CO16 — 仅缩小 GEMM 输出通道 tile 增加独立 CTA

Orchestrator Agent2；candidate `r2_o2_conv2d`；base `r1_o1_conv2d`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/conv2d.py`；SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Memory/Utilization`；confidence `low`。

目标：`_conv2d_im2col_kernel:354-367`；`_conv2d_patch_gemm_kernel:371-395`；`Conv2d.forward fast guard/launch:503-546`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"patch_shape": [2048, 576], "gemm_BM": 32, "gemm_BN": 16, "gemm_BK": 32, "gemm_grid": [64, 4], "num_warps": 4, "num_stages": 2}`。

实施步骤：

1. 复制同一 winner，保留原patch构造和形状；只改GEMM输出通道tile32→16，并将grid从(64,2)改(64,4)。
2. co=pid1*16+arange(16)、acc=[32,16]；A保持[32,32]、B改[32,16]，仍18次q循环fp32 dot。
3. bias按16个co广播一次，输出用co[:,None]*1024+spatial[None,:]与trans(acc)写[16,32]；保持co/p mask，所有输出恰好写一次。
4. 核对256CTA launch与编译资源，完成正确性/通用fallback检查，再独立测包含原producer的完整目标调用。

预期影响指标（待测）：静态GEMM CTA128→256、acc元素1024→512；重复patch读取/编译资源；两核总graph median/P95。

风险：CTA128→256会让patch沿co块重复读取次数2→4，并增加调度成本，可能比winner更慢。；这是已有patch GEMM的co分块实验，不是上轮已慢的原implicit-conv M32/NCHW重写。

验证：遵循下节validation_contract；逐channel检查bias和NCHW地址；原mixed tolerance、边缘/小形状/no_bias用例不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### mm：三份独立候选

#### P597-R2-MM-O0-BN16 — 缩小 N tile 提高小 M GEMM 并发

Orchestrator Agent0；candidate `r2_o0_mm`；base `r1_o0_mm`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mm.py`；SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Compute`；confidence `low`。

目标：`_mm_o0_smalltile_kernel:578-604`；`_mm_o0_smalltile:622-628`；`mm/mm_out:631-687`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BM": 16, "BN": 16, "BK": 32, "grid": [64], "num_warps": 4, "num_stages": 2}`。

实施步骤：

1. 复制 r1_o0_mm；仅修改smalltile helper的BN32→16与grid32→64，保持M15/N1024/K160 guard。
2. rows/arange、B列偏移、输出store均使用BN参数；仍是5次BK32 fp16输入/fp32 dot，BM16、4warps/2stages不变。
3. mm与mm_out共用改后的helper；原SYRK/streamK/general和输出dtype分派保留，不增加scratch或merge。
4. 完成目标原双阈值、target mm_out身份与小形状检查，保存64CTA资源并独立测该目标。

预期影响指标（待测）：静态CTA32→64；A重读、registers/shared/spills；graph median/P95、原abs/relative阈值。

风险：A会被64个CTA重读且更小dot tile可能降低Tensor Core效率，64CTA仍少于108SM。；原相对误差对近零值敏感，不得因分组/调度变化放宽。

验证：遵循下节validation_contract；target mm_out连续out；非连续out/转置输入仍走既有fallback，mm返回dtype不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-MM-O1-BK64 — 仅增加 K tile 并正确处理32项尾部

Orchestrator Agent1；candidate `r2_o1_mm`；base `r1_o0_mm`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mm.py`；SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Compute`；confidence `low`。

目标：`_mm_o0_smalltile_kernel:578-604`；`_mm_o0_smalltile:622-628`；`mm/mm_out:631-687`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BM": 16, "BN": 32, "BK": 64, "grid": [32], "num_warps": 4, "num_stages": 2}`。

实施步骤：

1. 复制同一 r1_o0_mm，保持BM16/BN32/grid32，只将helper BK32改64。
2. K循环为0、64、128三步；最后tile只读ks128..159，ks160..191的A和B均mask并other=0，不能把尾块删掉或重复计算。
3. 保持顺序fp32 tl.dot累加、最终一次fp16 cast、4warps/2stages和原mm/mm_out分派，不加split-K或中间输出。
4. 记录mask尾部编译与资源；原目标/近零及新随机输入正确后由后续独立测完整调用。

预期影响指标（待测）：K迭代5→3、含32零padding槽；registers/shared/spills；graph median/P95与原双阈值。

风险：三步BK64实际计算192个K槽，额外32零槽可能抵消循环减少；资源增加且归约分组可能改变舍入。；不能重试上轮两核split-K或SIMT乘积归约。

验证：遵循下节validation_contract；特别检查非零最后32项输入与近零输出；mm_out身份、fallback与原阈值不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-MM-O2-UNROLL5 — 保持分块仅展开五步 K 循环

Orchestrator Agent2；candidate `r2_o2_mm`；base `r1_o0_mm`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mm.py`；SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Compute`；confidence `low`。

目标：`_mm_o0_smalltile_kernel:578-604`；`_mm_o0_smalltile:622-628`；`mm/mm_out:631-687`。

文档来源：`Memory.md`、`Utilization.md`、`Compute.md`、`Optimization/Memory/gemm.md`、`Optimization/Utilization/gemm.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BM": 16, "BN": 32, "BK": 32, "grid": [32], "num_warps": 4, "num_stages": 2, "K_loop": "tl.static_range(0,160,32)"}`。

实施步骤：

1. 复制同一winner；BM16/BN32/BK32/grid32、4warps/2stages全部保持。
2. 将smalltile核for k_start in range(0,K,BK)替换为tl.static_range(0,K,BK)，使五步加载地址在编译时展开；保持同一acc按0/32/64/96/128顺序tl.dot。
3. 不增加第二累加器、不拆分和重排求和、不改输入精度或缓存；mm/mm_out原helper共同生效。
4. 检查IR/PTX控制流、加载/计算排程、代码体积和资源；若编译器早已等价展开，标记equivalent，不报告优化收益。
5. 完成目标双阈值与通用API验证后独立计时；不得用JIT编译时间替代graph GPU主指标。

预期影响指标（待测）：循环控制/静态地址指令与代码体积；registers/shared/spills；graph median/P95。

风险：展开可能增加代码体积和寄存器，或失去原流水；编译器也可能已自动完成同一变换。

验证：遵循下节validation_contract；目标输出及target mm_out、其他shape/dtype fallback；原fp32累加顺序和阈值保持。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### mv：三份独立候选

#### P597-R2-MV-O0-WARP1 — 一行一 warp 的整行归约

Orchestrator Agent0；candidate `r2_o0_mv`；base `r1_o0_mv`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mv.py`；SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_mv_o0_row_kernel:73-79`；`_mv_o0_row_scenario:82-92`；`mv fast launch:101-107`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/gemv.md`、`Optimization/Utilization/gemv.md`、`Optimization/Utilization/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK": 1024, "grid": [160], "num_warps": 1, "num_stages": 1}`。

实施步骤：

1. 复制 r1_o0_mv；仅把 exact target row kernel launch num_warps4改1，BLOCK1024/grid160不变。
2. 保持完整1024项fp32 product与一次tl.sum、原mask/store，不将每行拆成多个CTA或增加部分和。
3. 核对SM80编译生成的warp内归约、shared与registers/spills，检查是否减少原16字节shared通信。
4. 目标原abs/relative阈值与新随机输入通过后独立测完整mv，保留通用stride/dtype fallback。

预期影响指标（待测）：每CTA线程128→32（静态）；shared/归约指令、registers/spills；graph median/P95。

风险：单warp每线程处理更多值，可能增加寄存器或降低隐藏访存延迟能力；不能保证一warp比四warp快。

验证：遵循下节validation_contract；目标fp16所有项、近零输出及small_fp16/fp32；fp32 product/sum后才cast。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-MV-O1-ROWS2 — 一次加载两整行并共享向量

Orchestrator Agent1；candidate `r2_o1_mv`；base `r1_o0_mv`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mv.py`；SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_mv_o0_row_kernel:73-79`；`_mv_o0_row_scenario:82-92`；`mv fast launch:101-107`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/gemv.md`、`Optimization/Utilization/gemv.md`、`Optimization/Utilization/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"ROWS": 2, "BLOCK": 1024, "grid": [80], "num_warps": 4, "num_stages": 1}`。

实施步骤：

1. 复制同一winner，新fast核rows=pid*2+arange(2)、cols=arange(1024)，grid80；保持4warps/1stage。
2. 读取A[2,1024]并升fp32，vec[1024]只load一次升fp32后按行广播；逐行axis1做一次完整product/sum，无K循环、无临时tensor。
3. 按rows写两个输出，保持row/col mask与最终fp16 cast；只替换原exact fast dispatch。
4. 记录新二维布局与资源，验证两行互不混合、160行覆盖和原数值阈值，再独立测目标。

预期影响指标（待测）：静态CTA160→80、vec逻辑重复读次数减半；registers/shared/spills；graph median/P95与原误差阈值。

风险：grid80小于108SM，vec读取次数虽160→80但并发可能变差；上轮4行分段ILP为2.20160us，本轮仅2行整行而不复用其循环实现。；更大的局部tile和广播布局可能增加寄存器/通信。

验证：遵循下节validation_contract；两相邻行刻意取不同幅值/正负号以检查axis，保留small dtype/stride用例。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-MV-O2-VECRETAIN — 只对重复读取的 vec 设置保留策略

Orchestrator Agent2；candidate `r2_o2_mv`；base `r1_o0_mv`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/mv.py`；SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_mv_o0_row_kernel:73-79`；`_mv_o0_row_scenario:82-92`；`mv fast launch:101-107`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/gemv.md`、`Optimization/Utilization/gemv.md`、`Optimization/Utilization/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK": 1024, "grid": [160], "num_warps": 4, "num_stages": 1, "A_load": "unchanged", "vec_load": "cache_modifier=.ca, eviction_policy=evict_last"}`。

实施步骤：

1. 复制同一winner，保持一行一个CTA和原所有算术/launch配置。
2. 仅给row kernel的vec tl.load显式设置cache_modifier=.ca与eviction_policy=evict_last；A load不变，不增加预加载核或输入缓存。
3. 检查生成PTX是否有不同的vec eviction hint；后端不支持或结果等价时如实报告，不能替换为未约定的其它cache组合。
4. 目标原断言和每次更换vec输入正确后独立测相同热graph，记录策略可能无收益或退化。

预期影响指标（待测）：生成vec load eviction hint；工作与逻辑I/O不变、registers/spills；graph median/P95。

风险：vec只有2KB，可能本来就始终命中；hint只是建议，不保证缓存驻留或实际内存流量降低。；同warp数/同CTA布局保证仅比较vec缓存策略，不能把无硬件计数器的逻辑复用称为实测命中率。

验证：遵循下节validation_contract；两次调用使用不同vec并校验真实计算，small/fallback不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### softmax：三份独立候选

#### P597-R2-SOFTMAX-O0-WARPS1 — 固定单行核仅使用一个 warp

Orchestrator Agent0；candidate `r2_o0_softmax`；base `r1_o0_softmax`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/softmax.py`；SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_softmax_sm80_row_kernel:448-470`；`softmax_out fast guard/launch:511-539`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK_N": 1024, "grid": [1024], "num_warps": 1, "num_stages": 1}`。

实施步骤：

1. 复制 r1_o0_softmax，只将 exact target row kernel launch num_warps4改1，grid1024/BLOCK_N1024/1stage不变。
2. 逐条保留fp32 load、max、全-inf时max置0、exp、sum与除法；不改数值算法、dtype和out guard。
3. 检查warp内max/sum与shared/registers/spills；原目标、half_to_float与out语义及特殊值行通过后独立测目标。
4. 若1warp无法提高目标而仍正确，保留原winner；不暗中附加row batching或持久调度。

预期影响指标（待测）：每CTA线程128→32（静态）；max/sum通信、shared/registers/spills；graph median/P95。

风险：每线程元素更多，exp与访存并行度可能下降；行内通信少也不代表目标必然更快。

验证：遵循下节validation_contract；exact-shape out、half_to_float=True、all-inf/NaN/极大有限值与新输入；保持全负无穷行NaN以及通用反向路径。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-SOFTMAX-O1-PERSIST216 — 固定单行算法用有界 CTA 轮转行

Orchestrator Agent1；candidate `r2_o1_softmax`；base `r1_o0_softmax`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/softmax.py`；SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_softmax_sm80_row_kernel:448-470`；`softmax_out fast guard/launch:511-539`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`、`Memory.md`、`Utilization.md`、`Optimization/Memory/elementwise-fusec.md`、`Optimization/Utilization/elementwise-fused.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"BLOCK_N": 1024, "grid": [216], "row_loop": "range(pid,1024,216)", "num_warps": 4, "num_stages": 1}`。

实施步骤：

1. 复制同一winner；新fast kernel以pid=program_id(0)，for row in range(pid,M,216)处理互不重叠的行，grid216、4warps/1stage。
2. 每次循环只持有一行，原1024列load→fp32 max/exp/sum/div→store算术逐条保留，所有行都从本调用input重新读取。
3. 前160个CTA处理5行，后56个处理4行，合计1024；没有跨CTA状态、原子、额外scratch或输入数据缓存。
4. 记录216CTA与循环资源；检查行尾/最后1023行与所有out/half_to_float特殊值语义，再独立测完整调用。

预期影响指标（待测）：静态CTA1024→216，行覆盖1024不变；registers/spills与循环控制；graph median/P95。

风险：设备端行循环增加串行依赖，可能比原1024独立CTA更慢；216=2×108仅是固定实验点，不是实测最佳occupancy。；不适用文档中的K3 grid上限，不允许用少算行换取更短时间。

验证：遵循下节validation_contract；刻意使每行max/概率不同，特别检查rows864..1023；同validation_contract与特殊值/half/out。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-SOFTMAX-O2-ROWS2 — 两个整行的二维并行稳定归约

Orchestrator Agent2；candidate `r2_o2_softmax`；base `r1_o0_softmax`；优先级 **P2**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/softmax.py`；SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`。

bottleneck: `insufficient_data`；Judge主假设 `Memory`；本计划假设轴 `Utilization/Memory`；confidence `low`。

目标：`_softmax_sm80_row_kernel:448-470`；`softmax_out fast guard/launch:511-539`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"tile": [2, 1024], "grid": [512], "num_warps": 4, "num_stages": 1}`。

实施步骤：

1. 复制同一winner，增加exact-shape fast kernel：rows=pid*2+arange(2)、cols=arange(1024)，grid512、4warps/1stage。
2. 一次读取[2,1024]并升fp32，沿axis1独立max，逐行全-inf max置0，再exp、axis1 sum与除法；输出两行不做串行row-pair循环。
3. 保持out dtype cast、half_to_float和原guard/resize检查，不沿row轴归约，不修改backward或非目标分支。
4. 记录二维layout资源；原目标与两行差异/特殊值/out验证通过后独立计时。

预期影响指标（待测）：静态CTA1024→512；二维layout、registers/shared/spills；graph median/P95。

风险：上一轮4行二维tile3.79904us慢于当前3.64544us；本轮是未试2行/512CTA的较小折中，不再重试4行tile或4行串行pair。；二维layout可能增加寄存器或lane通信，即使CTA减少也可能退化。

验证：遵循下节validation_contract；相邻两行分别全-inf/普通或截然不同幅度以排除串行污染与axis错误；half_to_float/out/fallback与原容差不变。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

### topk：三份独立候选

#### P597-R2-TOPK-O0-LOCALU32 — 局部归约用32位键并保留全局64位契约

Orchestrator Agent0；candidate `r2_o0_topk`；base `r1_o0_topk`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/topk.py`；SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Compute/Utilization`；confidence `low`。

目标：`_topk_sm80_local_kernel:28-54`；`_topk_sm80_merge_kernel:58-79`；`topk fast guard/scratch/launch:111-160`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`、`Compute.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"local_BLOCK": 4096, "local_grid": [256], "local_warps": 4, "merge_BLOCK": 4096, "merge_warps": 8, "scratch": [256, 10], "num_stages": 1}`。

实施步骤：

1. 复制 r1_o0_topk；仅替换local kernel内部key表示，保留原fp16 bits→16位value_key编码（±0归一、NaN=0xffff）。BLOCK4096/grid256、10轮与4warps/1stage不变。
2. local_id=arange(4096)；构造uint32 local_key=(1<<28)|(value_key<<12)|(4095-local_id)，invalid为0。16位值序+12位块内反向索引+valid位总29位，最大<2^29；每轮tl.max只对这些32位key归约，删除且仅删除keys==best的唯一元素。
3. 每轮从best解local_id=4095-(best&4095)、best_value_key=(best>>12)&0xffff、global_idx=block*4096+local_id，恢复原full_key=(1<<48)|(best_value_key.to(tl.int64)<<32)|(0xffffffff-global_idx)，写原scratch[256,10] int64。块内相等值按小local_id选，等同小global_idx，故局部top10集合保持。
4. 原merge kernel与所有launch/fast guard完全保留，输出仍从原input按解出的索引读取；不得用value相等屏蔽多个元素。
5. 检查生成的局部max/keys实际是32位、registers/spills变化，执行topk精确语义和构造性tie/inf/NaN用例，再独立计时。

预期影响指标（待测）：局部比较/存活key宽64→32；local registers/thread与spills；完整两核graph median/P95、精确唯一索引。

风险：位宽、位移、无符号比较和解码一旦出错会错选或重复；valid位不能与value_key重叠。；没有修改merge，所以仅归因局部键宽；全局输出索引必须仍是int64，不能将完整全球值+索引硬塞32位。

验证：遵循下节validation_contract；完整原topk smoke，加同一块内全相等、跨块相等、-inf和NaN最多/少于10个的情况；比对精确多重集合与唯一合法索引。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-TOPK-O1-TREE1024 — 小局部块加三级 top10 裁剪

Orchestrator Agent1；candidate `r2_o1_topk`；base `r1_o0_topk`；优先级 **P2**；change_kind `explicit_interacting_combination`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/topk.py`；SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Compute/Utilization`；confidence `low`。

目标：`_topk_sm80_local_kernel:28-54`；`_topk_sm80_merge_kernel:58-79`；`topk fast guard/scratch/launch:111-160`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"local_BLOCK": 1024, "local_grid": [1024], "middle_group_blocks": 32, "middle_grid": [32], "middle_BLOCK": 512, "final_BLOCK": 512, "final_grid": [1], "warps": [4, 4, 8], "num_stages": 1, "scratch_keys": [10240, 320]}`。

实施步骤：

1. 复制同一winner；本计划仍使用原完整int64 key编码，不叠加O0的32位表示。local BLOCK4096改1024、grid256改1024，每块精确选10个，写scratch1[1024,10]。
2. 增加middle prune kernel：每CTA读取连续32个局部列表的320个full keys，pad到512，十轮max并每轮删除唯一best，写scratch2[group,rank]；grid32、4warps/1stage。
3. 最终merge沿用原decode/gather/store逻辑，输入scratch2的320个key，BLOCK512、1CTA/8warps/1stage，十次唯一max输出。local仍4warps/1stage。
4. scratch总(10240+320)*8=84480字节，每次调用新建且完全写入；三次kernel全部计时。每个层级在互不重叠组上保留top10，全局top10必在所属组的top10，按同一全序归纳保证精确性。
5. 验证中间候选与全局结果都无重复索引，收集三核资源和总graph时间；不得只测final或忽略新增launch。

预期影响指标（待测）：local max范围4096→1024、final范围4096→512（静态）；三级launch开销、scratch84480字节、各核资源；三核总graph median/P95和精确topk语义。

风险：这是明确的组合方案：缩小local归约范围需增加树层控制候选量；多一次launch、更多scratch/CTA可能使整体变慢。；每层必须保留10个真实不同索引，不能只取局部最大或用padding填满有效结果。

验证：遵循下节validation_contract；全部精确topk smoke；构造全局十个最大值都位于一个1024块、分布在32块组边界以及全相等输入。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。
#### P597-R2-TOPK-O2-HEADMERGE — 利用局部列表有序性只归约256个表头

Orchestrator Agent2；candidate `r2_o2_topk`；base `r1_o0_topk`；优先级 **P1**；change_kind `single_variable`。

current_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners/topk.py`；SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`。

bottleneck: `insufficient_data`；Judge主假设 `Utilization`；本计划假设轴 `Compute/Utilization`；confidence `low`。

目标：`_topk_sm80_local_kernel:28-54`；`_topk_sm80_merge_kernel:58-79`；`topk fast guard/scratch/launch:111-160`。

文档来源：`Memory.md`、`Utilization.md`、`Optimization/Memory/reduction.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`、`Compute.md`。只迁移通用原则，不采用K3专属接口。

固定配置：`{"local": "unchanged", "scratch": [256, 10], "merge_lanes": 256, "merge_grid": [1], "merge_warps": 8, "num_stages": 1}`。

实施步骤：

1. 复制同一winner，local kernel/4096块/256CTA/原int64 key和scratch[256,10]逐条保留；这些局部列表已按同一key降序。
2. 替换merge：一CTA、8warps/1stage，lanes=arange(256)，每lane持有其列表rank=0及head=load(scratch+lane*10)。
3. 重复10次：best=tl.max(heads)，按原full key解global_idx并gather原input写values/indices；winner=(heads==best)只命中唯一列表。
4. 只有winner lane的rank加1，按rank<10 masked load该列表下一个key，耗尽时head=0；其余head在寄存器保留，不重读整个候选数组。各轮从当前256个表头取max是有序多路合并，不会遗漏列表深处更大元素。
5. 删除旧4096长merge向量与全数组mask更新，保持全局key/索引唯一与原API guard。验证十个结果可连续来自同一列表，再收集新merge资源并独立测完整两核。

预期影响指标（待测）：merge每轮max长度4096→256；merge registers/shared/spills与依赖load；完整两核graph median/P95、精确唯一索引。

风险：rank只可推进命中列表；若对所有相等value的列表推进会漏选，必须比较完整唯一key。；每轮masked依赖load可能拉长关键路径；原scratch按列表stride10读取也可能不如连续加载，需测总时间。

验证：遵循下节validation_contract；完整精确topk smoke；十个最大值同一局部块、跨块tie、全-inf、NaN与signed-zero；排序/多重集合/gather全部保持精确。

前置与回退：引用本节共同契约（JSON `prerequisites_ref` / `fallback_ref`）。

## validation_contract / 构建与验证交接

- build: 完整.py文件由importlib从候选目录加载，Triton首次支持的CUDA调用JIT；无独立C++/CUDA扩展构建。可先对新候选做python语法检查，再在SM80按相同调用触发JIT。
- reference: Operator/intro/<op>.md与Operator/benchmark/<op>_benchmark.py已读；原benchmark与baseline/source冻结副本逐字节一致。保持sections0-4的原输入/参考/断言，后续沿用现有runner替换section5长sleep/loop的协议。
- measurement: GPU0独占、各候选串行进程；实现worker可并行，GPU实测串行。原warmup5+额外20；graph100calls/replay、warmup replay5、3blocks×50samples=150；主指标gpu_graph median us/call，另记P95/CV/block median/eager/e2e。全调用所有kernel、scratch重建和copy计入；不flush、不改变数据和精度开关。
- selection: 与同一op的round1 winner在本轮相同设备/条件独立比较；前后两次采样均超出max(2%,2×所有比较CV,独立median漂移)才提升。噪声内保留winner，不合并两次原始样本。
- correctness_gate: 21份候选均需原目标断言与原smoke零新失败；本轮aminmax small_out也必须passed（不能豁免）。保留原small_out不变，另外添加形状/stride/身份/特殊值检查。topk原断言之外维持全部精确语义检查。
- incumbent_known_defect: 仅对测量未经修改的r1_o1_aminmax incumbent可用round1/profile/known-smoke-failures.json披露既有small_out；新r2候选命令不传该豁免文件。不能为让incumbent通过而修改当前winner。
- kernel_identity: 保存性能diff、兼容性diff、完整候选源码hash、plan_id、base_candidate_id、fixed_configuration、JIT/资源元数据与实际launch；完全相同IR/配置标记equivalent。

runner: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runner.py`；smoke: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/smoke_checks.py`。

命令模板（后续执行，Analyze未运行）：完整argv与环境在JSON `validation_contract.command_template/environment`；候选不带 `--known-smoke-failures`，原aminmax incumbent单独允许记录已知缺陷。每轮首测/复测用不同output-dir，保留全部源码、原始样本与失败原因。

## rejected_options

- abs:216CTA grid-stride循环 / 输入.cg：round1已测3.96288/4.20864us，均慢于当前3.38944us；不重试相同实现。O0无循环更大单块、O2只改store策略。
- aminmax:BM4 / BM8 tuple reduce：round1分别2.90816/2.62144us，慢于BM16的2.50880us；本轮不用相同BM4或BM8树方案。
- mm:两核split-K / SIMT全乘积归约：round1分别3.47136/3.74784us，慢于当前3.08224us；K160不再用相同scratch+merge或同一SIMT替代。
- mv:4段split-K / 四行K256循环ILP：round1分别2.96960/2.20160us，慢于2.08896us；不重复新增launch或四行分段实现。ROWS2是完整两行、无K循环的新点。
- softmax:四行二维tile / 四行serial-pair：round1分别3.79904/4.61824us，慢于当前3.64544us；不重复原配置。ROWS2仅探索较小二维tile，保留退化风险。
- conv2d:原implicit-conv M32 / NCHW交换dot轴：round1分别41.19552/30.14656us，慢于当前显式patch的18.56512us；本轮只从winner两阶段路径改变独立变量。
- topk:4096路int64全排序 / 原八核radix histogram：round1分别127.00672/41.96352us，慢于27.06432us；不重试相同sort网络或八launch流程。
- K3/RVV、smt/raw/vfwmacc、TCM/pack、K3 grid<=256约束：本机为CUDA SM80，目标文档里这些是另一架构专属实现或历史限制；仅迁移通用原理，不复制接口或性能结论。
- SM90 cluster remote/TMA/warpgroup、跨双GPU拆分：当前winner guard为SM80且原bench单GPU0；不引入硬件不匹配机制或改变benchmark设备/通信契约。
- fp16 sum/accumulator、TF32/FP8近似、移除稳定softmax最大值、按已知随机范围裁剪：违反精度/稳定性或通用输入语义；aminmax HALFCOMPARE仅比较已表示的fp16值，不做低精度累加。
- 泛化融合相邻算子、缓存patch/输入结果、硬编码topk值、重复/越界topk索引：独立benchmark无相邻算子可合法融合；其余不是真实完整计算或违反API；所有输出必须基于本次输入。
- 按Compute/reduction.md建议放宽容差、修改small_out测试或继续豁免该错误：任务明确固定原阈值与未修改用例；本轮aminmax必须实修out形状和写入语义。

## orchestrator_input

三个Orchestrator各读取JSON里分配给自己的七份计划；每份从operator_inputs指定的同一个当前winner复制。建议每个Orchestrator按abs+aminmax、mm+mv+conv2d、softmax+topk三组隔离worker实现；GPU验证串行。Conductor负责后续派发，本任务未创建worker或联系角色。

|Orchestrator|选定plan_id|
|---|---|
|Agent0|`P597-R2-ABS-O0-BLOCK4096`、`P597-R2-AMINMAX-O0-BM32`、`P597-R2-CONV2D-O0-PATCHQP`、`P597-R2-MM-O0-BN16`、`P597-R2-MV-O0-WARP1`、`P597-R2-SOFTMAX-O0-WARPS1`、`P597-R2-TOPK-O0-LOCALU32`|
|Agent1|`P597-R2-ABS-O1-WARPS2`、`P597-R2-AMINMAX-O1-WARPS8`、`P597-R2-CONV2D-O1-BK64`、`P597-R2-MM-O1-BK64`、`P597-R2-MV-O1-ROWS2`、`P597-R2-SOFTMAX-O1-PERSIST216`、`P597-R2-TOPK-O1-TREE1024`|
|Agent2|`P597-R2-ABS-O2-STORECS`、`P597-R2-AMINMAX-O2-HALFCOMPARE`、`P597-R2-CONV2D-O2-CO16`、`P597-R2-MM-O2-UNROLL5`、`P597-R2-MV-O2-VECRETAIN`、`P597-R2-SOFTMAX-O2-ROWS2`、`P597-R2-TOPK-O2-HEADMERGE`|

候选输出位置约定：`Experiment/PASI-597/round2/orchN/candidates/<operator>.py` 与 `orchN/manifest.json`。每条manifest包含source/hash、plan/base、固定配置、性能diff、兼容性diff和验证/实测状态；尚未执行项明确not_run。保持完整文件供Profiler加载，禁止只交伪代码或没有实质修改的原样拷贝。

输入、文档和当前源码的精确SHA256清单见 `plans.json.input_sha256`；七份完整current_source无需再次猜测或寻找。共享根、不可变约束、benchmark模板、所有selected_plans也在JSON的orchestrator_input中。

## 本轮产物检查

- plans.json: 21个唯一plan_id、每算子3份、每Orchestrator7份；每项3–8个实施步骤、准确source/base/hash、风险、固定配置、文档、指标、验证、优先级和回退。
- 当前七份winner与origin哈希逐一匹配，原benchmark与冻结副本一致；只对文档与JSON做静态结构检查，没有执行GPU算子或benchmark。
- 无代码优化、无旧Iteration实现读取、无Kope-mem访问/记录、无提交/推送/PR、无角色唤醒、无附件重试。
