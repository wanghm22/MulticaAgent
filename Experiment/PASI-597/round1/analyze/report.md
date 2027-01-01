status: **ok**  
round: **1/3**；plans: **21**；delivery_status: **complete**；blocking: **false**

已逐个读取七个当前 winner 的完整源码、冻结 intro/benchmark、构建与计时契约、当轮基线及 Judge 正式报告/JSON。Judge 正式文件在分析期间可用，已读取，七个 `primary_bottleneck` 均为 `null`、`status=insufficient_data`。以下全是**低置信度、待验证假设**，没有测得或承诺提速，也没有确认主瓶颈。

共享产物仅供 Conductor/Orchestrator 在同一环境读取，未作为附件外部交付。JSON 的 `plans` 与本报告 `optimization_plan[]` 一一对应，可直接按 plan_id 创建独立实现。

## 输入、版本与约束

- 共享仓库根：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。任务检出：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-600-cfcfc2c7cd4c/workdir/MulticaAgent`。源提交：`481e7c1cbda80fa594289696837797a4b12cb3ba`。
- 当轮依据：`Experiment/PASI-597/baseline/{report.md,results.json,README.md,runner.py}`；`round1/judge-handoff.md`；正式 `round1/judge/{report.md,judgements.json}`。完整输入指纹见 plans.json 的 input_sha256。
- 当前输入为第一轮baseline，不使用旧优化版本。正式Judge与handoff一致：abs/aminmax的Memory、conv2d/mm/mv/softmax的Utilization都只是low假设；topk未选假设。
- 本机双A100，但共同计时仅GPU0 / SM80 / 108SM；Python3.10.12、torch2.14.1+cu126、Triton3.8.0、FlagGems5.5.0；沿用既有环境，不安装依赖。
- Nsight计数器ERR_NVGPUCTRPERM；logical bytes/time不是DRAM带宽，CTA/108不是occupancy。热重复场景容量可容于L2不证明全命中。
- Compute.md / Memory.md / Utilization.md 和每项列出的Optimization示例均已读；共享与任务检出对应文档逐字节相同。示例中的CPU/K3特有指令/性能结论不直接套用CUDA。

1. 只修改各候选自己的完整 <op>.py；从本轮 baseline 快照复制，禁止从 Iteration、外部优化实现或历史经验库取代码。七个算子之外不扩展范围，排除 flash attention。
2. 保留当前所有入口、参数、返回 shape/dtype/device、out/in-place/维度/keepdim/half_to_float 语义，以及原通用分支；fast path 只按公开 shape/stride/dtype/device/参数分派，且每次调用读取当前输入真实计算。
3. 新 fast path 仅在 CUDA SM80、各算子的基线形状与 dtype、输入连续且输出布局受支持时启用；其他情况运行原通用实现。不能把 CPU/K3 的 grid<=256、BM>=8、RVV/TCM 限制当成 CUDA 要求。
4. 新 kernel 对所有可能的越界 load 提供正确 other 和 mask；对输出提供边界 mask。浮点求和与 softmax 中间量保留 fp32；不启用 TF32、不降精度、不提前 cast 部分和。
5. out-of-place 不修改输入；abs_ 返回同一个输入对象；mm_out/aminmax out/softmax_out 保留现有对象、尺寸与 dtype 检查。若新核不支持给定 out stride，走原通用分支。
6. Conv2d fast path 放在 Conv2d.forward 的 kernel 分派处，保留共同的 ctx.save_for_backward 和全部元数据；backward 原实现保持可用。
7. 中间 scratch 必须每次调用分配且由本次 GPU kernel 完整初始化，大小由元数据决定；禁止缓存结果、依赖固定地址/种子/数值分布、CPU .item() 判定阈值、计时模式分支或 graph capture 中的 CPU 同步。
8. 不改 benchmark、冻结 .pt、原断言或容差；原 benchmark 弱检查不能代替 API 语义，特别是 topk 索引唯一性和真实 top-k 值集合。
9. 每个 plan 独立从 r0_baseline_<op> 实现；不叠加另一个 plan 的改动。共享 scaffold 可以相同，但 kernel/映射/配置差异必须落到源码并可审查。

## candidate_id、bottleneck 与分析过的代码热点

| operator / base_candidate_id | Judge主瓶颈 / 假设 | baseline graph median us | 当前热点 |
|---|---|---:|---|
| abs / `r0_baseline_abs` | null / Memory (low) | 3.645440 | abs.py:25-39：pointwise_dynamic(abs_func)->tl.abs；不是已证实缺少向量化，实际grid未暴露。 |
| aminmax / `r0_baseline_aminmax` | null / Memory (low) | 2.867200 | aminmax.py:148-175/243-257：当前已single-load，BM8/BN256/4warps，512CTA；不再建议重复“min/max融合读一次”。 |
| conv2d / `r0_baseline_conv2d` | null / Utilization (low) | 24.965119 | conv2d.py:132-177/430-464：原(spatial,co)布局，64CTA，18次hwc循环，NCHW跨通道访问与store；不能把低逻辑GB/s当低DRAM利用率。 |
| mm / `r0_baseline_mm` | null / Utilization (low) | 4.577280 | mm.py:69-154/424-445：BM16/BN64/BK256，16CTA，K160有效槽160/256，122880 shared bytes/CTA；106寄存器且0 compiler spills，不声称已有spill。 |
| mv / `r0_baseline_mv` | null / Utilization (low) | 2.293760 | mv.py:50-67/70-88：N160输出行、M1024归约长度；BLOCK_N4/BLOCK_M128，40CTA、8次K循环。 |
| softmax / `r0_baseline_softmax` | null / Utilization (low) | 9.707520 | softmax.py:205-263/489-505：inner_two_pass单launch，TILE_M16/BLOCK_N1024，64CTA，每CTA8对串行行；不是intro写的inner路径。 |
| topk / `r0_baseline_topk` | null / 未选择 (low) | 84.705276 | topk.py:22-56：最后一维torch.topk fallback；native kernel数/算法/临时存储均未知，不能称现有Triton radix实现。 |

## orchestrator_input 与分配

每个 Orchestrator 分配七个计划，均从相同算子的 r0 快照独立开始；不把 O0 的优化结果作为 O1/O2 的基线。建议每位 Orchestrator 后续创建三组隔离 worker：abs+aminmax、mm+mv+conv2d、softmax+topk；各组只写自己负责的文件。Analyze 本轮不派发、不联系其他角色。

| operator | Orchestrator Agent0 | Orchestrator Agent1 | Orchestrator Agent2 |
|---|---|---|---|
| abs | `P597-R1-ABS-O0-FLAT`：连续 fp32 的扁平单 tile kernel | `P597-R1-ABS-O1-PERSIST`：有界 CTA 的 grid-stride 多 tile 调度 | `P597-R1-ABS-O2-CACHE`：扁平 kernel 的 L1 绕过实验 |
| aminmax | `P597-R1-AMINMAX-O0-BM4`：小行块提高行间并发 | `P597-R1-AMINMAX-O1-BM16`：较大行块摊薄短归约调度 | `P597-R1-AMINMAX-O2-PAIRREDUCE`：min/max 元组联合归约树 |
| conv2d | `P597-R1-CONV2D-O0-M32`：减半空间 tile 增加 CTA | `P597-R1-CONV2D-O1-IM2COL`：显式 patch 重排后 GEMM | `P597-R1-CONV2D-O2-NCHW`：交换 dot 输出轴以匹配 NCHW 连续空间 |
| mm | `P597-R1-MM-O0-SMALLTILE`：小 M 专用的紧凑 Tensor Core K 循环 | `P597-R1-MM-O1-SPLITK`：五段 K 并行加确定性合并 | `P597-R1-MM-O2-SIMT`：按输出行的 SIMT 向量乘积归约 |
| mv | `P597-R1-MV-O0-ROW`：一行一个 CTA 的整行归约 | `P597-R1-MV-O1-SPLITK`：四段归约增加独立工作块 | `P597-R1-MV-O2-ILP4`：四行共享 vec 的独立累加链 |
| softmax | `P597-R1-SOFTMAX-O0-ROW`：一行一个 CTA 的稳定 softmax | `P597-R1-SOFTMAX-O1-TILE4`：四行二维 tile 的并行归约 | `P597-R1-SOFTMAX-O2-PAIR4`：仅缩小原 row-pair 的行批量 |
| topk | `P597-R1-TOPK-O0-HIERMAX`：分块十次 argmax 后合并候选 | `P597-R1-TOPK-O1-HIER_SORT`：分块排序网络裁剪到16候选再归并 | `P597-R1-TOPK-O2-RADIX16`：fp16全域两级值直方图与确定性tie压缩 |

建议各pack代码目录：`Experiment/PASI-597/round1/orch{0,1,2}/candidate0/code/<op>.py`。主JSON候选ID由既定runner形成 `r1_orch{n}_candidate0_<op>`。实现可并行，计时须同GPU0串行，避免互相干扰。

### 当前完整源码准确引用

- **abs**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`，完整模块 SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/abs_benchmark.py`，SHA256 `28c80b5346af382cd3d32085fbbda7312893d02309c06ba731154626c9415a4f`。
  正确性：连续 CUDA fp32 [1024,1024]，返回同 shape/dtype 的逐元素绝对值；输入不被 out-of-place abs 修改。；CPU torch.abs 参考：max_abs_err < 1e-5；max_rel_err < 1e-4，分母 clamp_min(1e-8)。
- **aminmax**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`，完整模块 SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/aminmax_benchmark.py`，SHA256 `0e0f77e89e6b3411a3446e372947ad909d80b20a5e3dd61758bce1b5c87f25a3`。
  正确性：连续 CUDA fp16 [4096,256]，dim=1、keepdim=False，返回两个 fp16 [4096] 张量；保留 fp32 归约与掩码 +/-inf identity 语义。；CPU fp32 torch.aminmax 参考：min_abs_err < 1e-2、max_abs_err < 1e-2，所有 min <= max；相对误差只是报告值，没有新增阈值。
- **conv2d**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`，完整模块 SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/conv2d_benchmark.py`，SHA256 `63b9a8bf19b6f87d76a198c10a87a7b65a46c1b4c56420aa7f96ffa72a1d4338`。
  正确性：CUDA fp16 x=[2,64,32,32]、weight=[64,64,3,3]、bias=[64]；stride=(1,1)、padding=(1,1)、dilation=(1,1)、groups=1；输出 fp16 [2,64,32,32]，保留 bias 与边界 padding 语义及 fp32 累加。；CPU fp32 torch.conv2d 参考：所有元素 |out-ref| <= 0.01 + 0.01*|ref|，violations == 0；不能替换成单独 max_abs_err < 0.01。
- **mm**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`，完整模块 SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/mm_benchmark.py`，SHA256 `5cf722660be5a519e283143658fb985ba0b68bc4defe94a1b1e562d8d44d938f`。
  正确性：CUDA fp16 [15,160] @ [160,1024] -> fp16 [15,1024]；保留 fp32 累加、M/K 边界 mask 和完整 K=160 求和。；CPU fp32 torch.mm 参考：max_abs_err < 1e-2 且 max_rel_err < 1e-2，分母 clamp_min(1e-3)。
- **mv**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`，完整模块 SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/mv_benchmark.py`，SHA256 `13634a57834c5221da4b1a16e52511de36314c285e1ecc82cab25220de7cdd37`。
  正确性：CUDA fp16 matrix=[160,1024]、vector=[1024] -> fp16 [160]；保留 fp32 累加与全部 1024 项求和。；CPU fp32 torch.mv 参考：max_abs_err < 1（原阈值）且 max_rel_err < 1e-2，分母 clamp_min(1e-3)。
- **softmax**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`，完整模块 SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/softmax_benchmark.py`，SHA256 `3d24025db13c2e000ba453aedbd16559469b21ae84f392cbfa316de3abe4d54d`。
  正确性：CUDA fp16 [1024,1024]，dim=-1、half_to_float=False -> 同 shape fp16；保留稳定 max-subtract、fp32 中间归约及完整行归一化。；CPU fp32 torch.softmax 参考：max_abs_err < 1e-2，max|row_sum-1| < 1e-2，所有输出 >=0；max_rel_err 仅报告不作新增断言。
- **topk**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`，完整模块 SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`；benchmark `Experiment/PASI-597/baseline/source/Operator/benchmark/topk_benchmark.py`，SHA256 `82019347a9119b03b31f1354c629a176eb1c9a61995a692abdc4b975d73fb377`。
  正确性：CUDA fp16 [1048576]，k=10、dim=-1、largest=True、sorted=True；返回 fp16 values[10] 与 int64 indices[10]，索引有效且指回实际元素。；CPU fp32 torch.topk 参考：values max_abs_err < 1e-2；gather_err < 1e-2；降序排序后的值集合 set_err < 1e-2。重复值允许不同合法索引，不要求与 CPU ref_indices 逐项相同；保持 top-k 及 sorted 语义。

### topk 共同全域/唯一索引契约

1. fast path guard: x 是 CUDA SM80、连续 1D fp16、L=1048576、k=10、规范化 dim=0、largest=True；sorted=True/False 都可返回降序，其他情况保留原 torch.topk fallback 与 k=0 分支。
2. 不假设有限值或 [-1,1]。先将 fp16 原始 bits 视作 uint16；普通数的升序 key = sign ? ((~bits)&0xffff) : (bits^0x8000)。把 +0/-0 都规范化到 0x8000；所有 NaN 的 key=0xffff，令 largest=True 时 NaN 优先，与 torch topk 的 NaN 排序方向对齐。正负 inf 自然有序。值最终从原 x[选中 idx] 读取，保留原 bits。
3. TK0/TK1 使用 int64 packed key = (int64(1)<<48) | (int64(value_key)<<32) | (0xffffffff-int64(global_idx))；低 32 位保留原下标的反序。无效/已选择 lane 的 key=0。有效 key 都大于 0，最大值唯一；相同值优先小下标，但不要求与 PyTorch 的 tie 索引逐项相同。
4. TK2 的 histogram 只统计 16 位 value_key；tie 用全局输入下标的 prefix rank 选择，不让 index bits 进入值 histogram。所有计数用 int32（L<2^31），索引输出 int64；不允许同一个 idx 写到两个输出槽。
5. 验证必须额外满足每行 indices.unique().numel()==k、0<=idx<L、values 与 x.gather 精确一致（NaN 使用 equal_nan）、sorted=True 时有序、与 torch.topk 的值多重集合精确相等（tie 索引可异）。所有相同值、全 -inf、混合 inf/NaN、正负零及少量极大值集中在单块均需测试。

## optimization_plan[]

P1 为优先实现的低复杂度/直接映射实验，P2 为高成本或收益不确定的对照；它们都未执行。`fixed_configuration` 是首版固定值；本轮先实现该固定值，不展开无界 autotune，任何额外调参须另给候选ID并保持单变量。所有“目标”均指待验证指标。

### abs

#### P597-R1-ABS-O0-FLAT — 连续 fp32 的扁平单 tile kernel

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_abs`；base_candidate_id `r0_baseline_abs`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`；SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory / Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-4`；`Optimization/Memory/elementwise-fusec.md:93`；`Optimization/Utilization/elementwise-fused.md:20`。
- **目标位置**：abs.py:25-39，abs/abs_ 分派和新 @triton.jit kernel。
- **独立变量**：连续 fp32 的扁平单 tile kernel。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK": 1024, "grid": [1024], "num_warps": 4, "num_stages": 1, "load_cache_modifier": ".ca", "store_cache_modifier": ".wb", "kernels": 1}`。

实施步骤：

1. 保留 abs_func 供通用 fallback；仅对连续 CUDA fp32 [1024,1024] 分派到新核。abs 用 torch.empty_like 分配输出；abs_ 以 A 同时作为输入/输出并返回 A。
2. pid 负责 offs=pid*1024+arange(1024)，一次 load、tl.abs、一次 store；mask=offs<numel，load other=0；load 明确 .ca，store .wb。禁止逐行 Python 循环或额外中间 tensor。
3. 固定 1024 CTA、4 warps、num_stages=1；shape 外仍走原 wrapper。

- **预期影响指标（假设）**：目标是规范连续 load/store 和简化生成路径；主指标 graph median，辅以 compiled grid、访存指令宽度和寄存器数。逻辑 I/O 仍为 8 MiB，不能声称省去输入/输出流量。
- **兼容性/正确性风险**：动态 pointwise 可能已经生成等价内核，故收益可能为零；不能用 Python wrapper 简化解释 graph replay 的改善。；fast guard 必须排除复杂 dtype/stride，abs_ 的非连续输入保留原路径。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查 PTX/TTIR 中一次读写骨架；与 O2 保持相同 block/grid/warps，仅 cache policy 有差异。；精确比对 fp32 结果、NaN/inf/±0；确认 abs 不改输入，abs_ 返回同对象并原地更新。复数、整数、非连续、空张量和非基线尺寸继续走原 wrapper。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_abs；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-ABS-O1-PERSIST — 有界 CTA 的 grid-stride 多 tile 调度

- **assigned**：Orchestrator Agent1；priority `P2`；candidate_id `r1_orch1_candidate0_abs`；base_candidate_id `r0_baseline_abs`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`；SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization / Memory 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/elementwise-fused.md:33`；`Optimization/Memory/elementwise-fusec.md:73`。
- **目标位置**：abs.py:31-39，新 persistent kernel 和 CUDA guard。
- **独立变量**：有界 CTA + grid-stride 调度。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK": 1024, "grid": [216], "stride_elements": 221184, "num_warps": 4, "num_stages": 1, "kernels": 1}`。

实施步骤：

1. 从 baseline 独立增加与 O0 相同的连续 fp32 fast-path 语义和单 tile 算术，load=.ca、store=.wb、BLOCK=1024、4 warps。
2. grid 固定 min(ceil(numel/1024),2*108)=216；kernel 用 for start in tl.range(pid*1024,numel,216*1024) 处理互不重叠的 tile，每次用同一向量 load/abs/store。
3. num_stages=1，不跨调用缓存；末轮 160 个 CTA 有第五个 tile，其余 CTA 四个 tile，所有 1048576 元素恰好覆盖。abs_ 与 abs 共用此核。

- **预期影响指标（假设）**：目标比较 1024 个短 CTA 与 216 个较长 CTA 的调度摊销及内存请求并发；graph median、CTA 数、循环轮数和寄存器/编译 spills。
- **兼容性/正确性风险**：每 CTA 串行循环可能减少并发且更慢；2*SM 只是初始实验配置，不是实测 occupancy。；不能照搬 K3 的上限计算公式而漏 tile；CUDA 并不要求 grid<=256。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；静态核对 grid-stride 集合覆盖且无重叠；与 O0 的算术、cache policy、block 相同，只改变 CTA 调度。；精确比对 fp32 结果、NaN/inf/±0；确认 abs 不改输入，abs_ 返回同对象并原地更新。复数、整数、非连续、空张量和非基线尺寸继续走原 wrapper。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_abs；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **受控对照**：与 ABS-O0-FLAT 的同 tile 骨架比较；不依赖 O0 产物。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-ABS-O2-CACHE — 扁平 kernel 的 L1 绕过实验

- **assigned**：Orchestrator Agent2；priority `P2`；candidate_id `r1_orch2_candidate0_abs`；base_candidate_id `r0_baseline_abs`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`；SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory 假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-4`；`Optimization/Memory/elementwise-fusec.md:93`。
- **目标位置**：abs.py:31-39，新 flat kernel 的 tl.load cache_modifier。
- **独立变量**：load cache modifier .ca -> .cg。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK": 1024, "grid": [1024], "num_warps": 4, "num_stages": 1, "load_cache_modifier": ".cg", "store_cache_modifier": ".wb", "kernels": 1}`。

实施步骤：

1. 独立实现与 O0 相同的连续 fp32 [1024,1024] fast path：BLOCK=1024，grid=1024，4 warps，1 stage，tl.abs，store=.wb。
2. 唯一实验变量是 tl.load(cache_modifier=".cg")，与 O0 的 .ca 对照；请求在 L2/全局层缓存，不占用普通 L1 数据缓存。
3. 保持输出分配和 abs_ 路径相同；不增加预热、cache flush、软件预取或跨调用状态。

- **预期影响指标（假设）**：待验证 L1 分配策略是否影响流式 abs 的 graph median；编译 PTX load cache modifier 必须确有差异，逻辑 bytes 不变。
- **兼容性/正确性风险**：热重复可能依赖 L1，也可能主要由 L2 供给；不能预言 .cg 更快。；若编译器对照两版生成相同访存策略，应报告无独立实验效果，不宣称新优化。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查 O0/O2 PTX 的 .ca/.cg 差异；固定其他配置逐项对照，不能同时改 BLOCK。；精确比对 fp32 结果、NaN/inf/±0；确认 abs 不改输入，abs_ 返回同对象并原地更新。复数、整数、非连续、空张量和非基线尺寸继续走原 wrapper。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_abs；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **受控对照**：受控对照为 ABS-O0-FLAT，独立从 baseline 实现；文档只提供数据供给原则，CUDA cache modifier 是本轮推导。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### aminmax

#### P597-R1-AMINMAX-O0-BM4 — 小行块提高行间并发

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_aminmax`；base_candidate_id `r0_baseline_aminmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`；SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory / Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-4`；`Utilization.md:6-7`；`Optimization/Utilization/reduction.md:19`。
- **目标位置**：aminmax.py:148-175 single-load 核；243-257 fast-path launch。
- **独立变量**：BLOCK_M 8 -> 4。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK_M": 4, "BLOCK_N": 256, "grid": [1024], "num_warps": 4, "num_stages": 3, "kernels": 1}`。

实施步骤：

1. 保留原所有 generic/dim=None 分支，复制 aminmax_single_kernel 为 CUDA 专用版本；原 exact-shape guard 内额外要求 CUDA fp16。
2. 保持单次 load、fp32 双归约、±inf identity、1D 向量 store 不变，仅设 BLOCK_M=4、BLOCK_N=256、4 warps，grid=1024；不把 _BLOCK_M 全局改小，以免影响 dim=None。
3. out 分配、dim_compress、keepdim squeeze 仍走原代码；不拆成两个 min/max kernel。

- **预期影响指标（假设）**：目标减少每 CTA 活跃行数、观察寄存器与 CTA 并发的权衡；主指标 graph median，寄存器/shared/spills 与 CTA 几何作辅证。输入仍只读一次。
- **兼容性/正确性风险**：更多小 CTA 可能被调度成本抵消；原源码 BM<=4 的 K3 注释不是 SM80 失败证据，仍须实际正确性验证。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查 CUDA guard 真正选择 BM4 新核；相对 BM8 基线只改行块大小。；与 torch.aminmax 比较 NaN/inf/全正/全负/重复极值；检查 dim=1/-1、keepdim=True/False、out=(min,max) 的对象与形状；dim=None、多维 dim、非连续和不同 dtype 的原分支不得删。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_aminmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-AMINMAX-O1-BM16 — 较大行块摊薄短归约调度

- **assigned**：Orchestrator Agent1；priority `P1`；candidate_id `r1_orch1_candidate0_aminmax`；base_candidate_id `r0_baseline_aminmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`；SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory / Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-4`；`Optimization/Memory/reduction.md:22`；`Optimization/Utilization/elementwise-fused.md:33`。
- **目标位置**：aminmax.py:148-175 single-load 核；243-257 fast-path launch。
- **独立变量**：BLOCK_M 8 -> 16。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK_M": 16, "BLOCK_N": 256, "grid": [256], "num_warps": 4, "num_stages": 3, "kernels": 1}`。

实施步骤：

1. 从 baseline 独立复制 CUDA single-load 版本，只在原 4096x256 连续 fp16 fast path 使用。
2. 保持全部 min/max 算术、dtype、mask、store，设置 BLOCK_M=16、BLOCK_N=256、4 warps，grid=256、num_stages=3；不加入串行逐行循环。
3. 与 baseline BM8 以及 O0 BM4 是不同方向的行块对照；不修改 global _BLOCK_M 或 dim=None 的 tile。

- **预期影响指标（假设）**：目标比较 CTA 数 512->256 的调度摊销和每线程工作量；graph median 与编译寄存器/spills。不能把较少 CTA 自动视为更优。
- **兼容性/正确性风险**：tile 扩大可能升高寄存器压力/降低同时驻留；源码现有 0 spills 不证明新版本无 spills。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；确认 16 行二维 tile 一次并行 load，无 Python/设备逐行 loop；原断言与 out/keepdim 检查均须通过。；与 torch.aminmax 比较 NaN/inf/全正/全负/重复极值；检查 dim=1/-1、keepdim=True/False、out=(min,max) 的对象与形状；dim=None、多维 dim、非连续和不同 dtype 的原分支不得删。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_aminmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-AMINMAX-O2-PAIRREDUCE — min/max 元组联合归约树

- **assigned**：Orchestrator Agent2；priority `P2`；candidate_id `r1_orch2_candidate0_aminmax`；base_candidate_id `r0_baseline_aminmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`；SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization / Compute 指令路径假设，confidence=low，verified=false。
- **文档来源**：`Compute.md:5-6`；`Utilization.md:2-4`；`Optimization/Compute/reduction.md:22`；`Optimization/Memory/reduction.md:22`。
- **目标位置**：aminmax.py:168-175，独立 tl.min/tl.max 的归约树。
- **独立变量**：两次 reduce -> tuple reduce。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK_M": 8, "BLOCK_N": 256, "grid": [512], "num_warps": 4, "num_stages": 3, "reduction": "tuple min/max", "kernels": 1}`。

实施步骤：

1. 新 CUDA single-load 核沿用 BLOCK_M=8、BLOCK_N=256、4 warps、grid=512；读取与 ±inf mask 语义不变。
2. 定义 @triton.jit associative combiner combine(min_a,max_a,min_b,max_b) -> (tl.minimum(min_a,min_b),tl.maximum(max_a,max_b))；用 tl.reduce((min_v,max_v),axis=1,combine_fn=combine) 替换两个独立 reduce。
3. 保留 fp32 与 NaN 传播，最后各写一个 fp16 输出；不更改 BM、warp 数、load cache 或 output layout。

- **预期影响指标（假设）**：目标是让两个归约共享调度/通信阶段，检查 barrier/shuffle/shared 指令和 graph median；不减少数学比较次数或逻辑输入 bytes。
- **兼容性/正确性风险**：编译器可能已把两棵树合并，或联合树使寄存器更差；IR 相同则记为等价。；combiner 参数顺序和 NaN/signed-zero 行为易错，不能用不传播 NaN 的 max/min 代替。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；额外比较基线与新核对 NaN/inf、同值、±0 的结果；检查 TTIR/PTX 是否真的改变归约指令结构。；与 torch.aminmax 比较 NaN/inf/全正/全负/重复极值；检查 dim=1/-1、keepdim=True/False、out=(min,max) 的对象与形状；dim=None、多维 dim、非连续和不同 dtype 的原分支不得删。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_aminmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### conv2d

#### P597-R1-CONV2D-O0-M32 — 减半空间 tile 增加 CTA

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_conv2d`；base_candidate_id `r0_baseline_conv2d`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`；SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/gemm.md:74`；`Optimization/Memory/gemm.md:130`。
- **目标位置**：conv2d.py:72-202 forward核；430-464 forward launch。
- **独立变量**：主实验变量：空间tile64 ->32；显式零mask为CUDA正确性必要条件。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BLOCK_NI_HO_WO": 32, "BLOCK_CO": 32, "BLOCK_CI": 32, "grid": [64, 2, 1], "num_warps": 4, "num_stages": 2, "K_iterations": 18, "kernels": 1}`。

实施步骤：

1. 保留整个Conv2d类与forward共同尾部，在CUDA连续fp16基线形状、stride/pad/dilation=1、groups=1处调用一份专用forward核。
2. 复制原forward算术和18次hwc顺序，仅BLOCK_NI_HO_WO从64改32；BLOCK_CO=32、BLOCK_CI=32、4warps、2stages不变，grid=(64,2,1)=128 CTA。
3. 新核所有masked input/weight load明确other=0，bias不存在时用constexpr HAS_BIAS跳过load；padding贡献为0。其他参数继续原autotune forward，不覆盖实验缓存。

- **预期影响指标（假设）**：目标比较64与128 CTA的并行调度和资源规模；graph median、register/shared/spills与实际grid。
- **兼容性/正确性风险**：更多CTA重读weight，可能更慢；增CTA不证明动态利用率已提高。；边界masked load若缺other=0可能把未定义值参与dot，新核必须显式零填充。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；保持原循环/FP32累加与bias顺序，仅空间tile变化；记录所有128 CTA与完整前向耗时。；用相同混合容差检查四边和四角 padding、bias=None/非零、groups/stride/dilation/小通道及 same/valid 的 fallback；新 forward 必须仍保存原 input/weight，抽查 backward 与原实现的行为。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_conv2d；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-CONV2D-O1-IM2COL — 显式 patch 重排后 GEMM

- **assigned**：Orchestrator Agent1；priority `P2`；candidate_id `r1_orch1_candidate0_conv2d`；base_candidate_id `r0_baseline_conv2d`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`；SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory / Utilization 算法映射假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-5`；`Optimization/Memory/gemm.md:105`；`Optimization/Memory/gemm.md:120`；`Optimization/Utilization/gemm.md:74`。
- **目标位置**：conv2d.py:132-177 跨通道/空间的input寻址；440-464 kernel分派。
- **独立变量**：显式 patch 重排后 GEMM。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"patch_shape": [2048, 576], "patch_bytes": 2359296, "patch_BLOCK": 1024, "patch_grid": [1152], "BM": 32, "BN": 32, "BK": 32, "gemm_grid": [64, 2], "num_warps": 4, "num_stages": 2, "kernels": 2}`。

实施步骤：

1. 在同一Conv2d.forward基线fast guard内分配 fp16 patch[2048,576]，每次调用都重建；q=ci*9+kh*3+kw 与原weight[co,ci,kh,kw]的连续flatten顺序一致。
2. stage1 一维BLOCK=1024、grid=1152、4warps：从线性patch偏移解p/q，p映射(n,oh,ow)，q映射(ci,kh,kw)，ih=oh+kh-1、iw=ow+kw-1；原x越界读other=0，写完整patch。
3. stage2 BM32、BN32、BK32、4warps、2stages；grid=(64,2)，A=patch[p,q]，B=weight[co,q]的转置视图，通过指针stride加载，无需复制weight。18个q块tl.dot fp32累加。
4. bias在最后fp32 epilogue加一次，按NCHW输出stride写回；保存original ctx和其他fallback。scratch分配、重排、GEMM全部计入同一次调用。

- **预期影响指标（假设）**：目标以每次2359296字节patch写入和读取换取规则GEMM加载/简化地址计算；graph median必须包含两核，不把中间流量漏出模型。
- **兼容性/正确性风险**：约4.72MB额外patch流量和多一次launch可能抵消规则访问收益；禁止预缓存patch或weight值。；q顺序与baseline求和顺序不同；仍须通过原混合容差，尤其边缘。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；逐点核对patch角落和边界padding；检查所有576项都计算、bias仅加一次、输出为NCHW。；用相同混合容差检查四边和四角 padding、bias=None/非零、groups/stride/dilation/小通道及 same/valid 的 fallback；新 forward 必须仍保存原 input/weight，抽查 backward 与原实现的行为。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_conv2d；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-CONV2D-O2-NCHW — 交换 dot 输出轴以匹配 NCHW 连续空间

- **assigned**：Orchestrator Agent2；priority `P1`；candidate_id `r1_orch2_candidate0_conv2d`；base_candidate_id `r0_baseline_conv2d`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`；SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Memory / Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Memory.md:1-4`；`Optimization/Memory/gemv.md:79`；`Optimization/Memory/gemm.md:125`；`Optimization/Utilization/gemm.md:74`。
- **目标位置**：conv2d.py:143-200，input/weight tile布局和NCHW输出store。
- **独立变量**：dot与输出存储轴(spatial,co) -> (co,spatial)。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"CO_TILE": 32, "SPATIAL_TILE": 32, "CI_TILE": 32, "grid": [64, 2], "accumulator_axes": ["co", "spatial"], "num_warps": 4, "num_stages": 2, "K_iterations": 18, "kernels": 1}`。

实施步骤：

1. 专用fast path与ctx保留同O0；累加器改为[CO_TILE=32,SPATIAL_TILE=32]，grid=(ceil(2048/32),ceil(64/32))=(64,2)。
2. 每个原顺序hwc迭代加载 A=weight[co,ci,kh,kw] 形状[32,32]，B=x[n,ci,ih,iw]形状[32,32]，使spatial lane沿连续width方向。tl.dot(A,B,acc) fp32，18次迭代、other=0处理边界。
3. bias按co广播为[:,None]，直接按 NCHW c_stride/spatial偏移写[co,spatial]，使空间维连续；无需input/weight转置拷贝、无中间patch。4warps、2stages。

- **预期影响指标（假设）**：目标改变布局转换和load/store合并方式，减少NCHW跨channel散写；graph median、访存指令/布局转换与寄存器。与O0的tile元素数/grid一致，比较方向交换。
- **兼容性/正确性风险**：weight沿ci仍stride=9，不保证全部读都连续；Triton的dot布局转换可能抵消store合并。；spatial32跨行/跨batch需使用n/oh/ow映射与mask；不能把整个2048当无边界1D卷积。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；与O0同tile/grid检查，确认dot输出轴确实交换且最终store无需错转置；保留同18次贡献和混合容差。；用相同混合容差检查四边和四角 padding、bias=None/非零、groups/stride/dilation/小通道及 same/valid 的 fallback；新 forward 必须仍保存原 input/weight，抽查 backward 与原实现的行为。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_conv2d；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **受控对照**：与CONV2D-O0-M32同tile规模/grid作布局对照；独立从baseline实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### mm

#### P597-R1-MM-O0-SMALLTILE — 小 M 专用的紧凑 Tensor Core K 循环

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_mm`；base_candidate_id `r0_baseline_mm`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`；SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:2-7`；`Optimization/Memory/gemm.md:130`；`Optimization/Utilization/gemm.md:74`。
- **目标位置**：mm.py:69-154 general kernel；424-445 general_mm；575-648 mm/mm_out。
- **独立变量**：明确组合：BN=32、BK=32、stages=2 的轻量 tile。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BM": 16, "BN": 32, "BK": 32, "grid": [32], "K_iterations": 5, "num_warps": 4, "num_stages": 2, "kernels": 1}`。

实施步骤：

1. 增加 shared helper，在 mm 与 mm_out 通过正常 shape/dtype/输出检查后，仅对 fp16 连续 [15,160]@[160,1024] 和连续 fp16 out 使用新核。其他分支保留。
2. 新核 BM=16、BN=32、BK=32，grid=32；以 masked M<15 行加载（other=0），B 列连续，for k in range(0,160,32) 五次 tl.dot(a,b,acc) fp32 累加，最终一次 cast/store。
3. num_warps=4、num_stages=2，M/N/K 与 stride 在 exact fast path 可 constexpr；不使用原 ram%M 的虚假对齐提示，也不先复制/填充输入。

- **预期影响指标（假设）**：目标减少 BK=256 对160的 padding 与大 shared tile，同时把输出 N tile 从16增至32；graph median、shared/registers、实际 mma 指令/有效 K 比例。
- **兼容性/正确性风险**：这是明确的 tile 组合方向，BM不变、BN/BK/stages 联动；不能把收益单独归因某一参数。；32 CTA 仍少于108 SM，且5次循环可能增加开销；必须保持严格相对误差。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；核对每个输出完整累加5个32长K块，M tail 不读写越界；检查 tl.dot 仍为 fp16输入/fp32累加而非 TF32。；检查 M=15 的第16行不写出、K=160 全部计算；mm_out 的连续 out 与 strided out 分派、混合 dtype promotion、转置/切片、syrk/streamk/cluster 分派均保留。另用不同种子近零输出检查相对误差。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mm；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-MM-O1-SPLITK — 五段 K 并行加确定性合并

- **assigned**：Orchestrator Agent1；priority `P2`；candidate_id `r1_orch1_candidate0_mm`；base_candidate_id `r0_baseline_mm`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`；SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/gemm.md:64`；`Optimization/Memory/reduction.md:40`。
- **目标位置**：mm.py:424-445 dispatch；新 partial GEMM 和 merge kernel。
- **独立变量**：跨 CTA split-K + 必要 fp32 merge；不复用 O0 tile。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"BM": 16, "BN": 64, "split_K": 5, "K_per_split": 32, "partial_grid": [16, 5], "merge_BLOCK": 256, "merge_grid": [60], "scratch_bytes": 307200, "kernels": 2}`。

实施步骤：

1. 仅对基线形状/连续fp16输入与连续fp16输出分派；BM16、BN64，每个(pid_n,split)负责32个K，split=0..4。
2. stage1 grid=(16,5)，共80 CTA；BK=32、4 warps、2 stages，一次 tl.dot 输出 fp32 partial[5,15,1024]，按(split,m,n)存，M行mask。scratch 每次调用新建。
3. stage2 以256连续输出元素/CTA、grid=60、4warps，固定顺序读5个 fp32 partial 相加，最后cast fp16写 c；不用 atomic_add，不将 partial 先转 fp16。
4. mm/mm_out 共用helper；所有 scratch 和 merge 都计入同一次调用的 CUDA graph。

- **预期影响指标（假设）**：目标验证更多独立 K 工作是否抵消新增 launch 与307200字节 partial 的写读；主指标必须计两核总 graph median。
- **兼容性/正确性风险**：原K仅160，2核开销和额外614400字节 scratch流量可能超过并行收益；80 CTA也不是已测occupancy。；求和分组变化可能影响近零相对误差；必须保留fp32部分和、确定性merge。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查stage1所有scratch有效元素每次均写入、stage2无读旧数据；记录两核而非只量partial核。；检查 M=15 的第16行不写出、K=160 全部计算；mm_out 的连续 out 与 strided out 分派、混合 dtype promotion、转置/切片、syrk/streamk/cluster 分派均保留。另用不同种子近零输出检查相对误差。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mm；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-MM-O2-SIMT — 按输出行的 SIMT 向量乘积归约

- **assigned**：Orchestrator Agent2；priority `P2`；candidate_id `r1_orch2_candidate0_mm`；base_candidate_id `r0_baseline_mm`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`；SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization / Compute 算法映射假设，confidence=low，verified=false。
- **文档来源**：`Compute.md:5-6`；`Utilization.md:4-7`；`Optimization/Utilization/reduction.md:19`；`Optimization/Memory/gemv.md:89`。
- **目标位置**：mm.py:424-445，新小M direct-reduction核。
- **独立变量**：Tensor Core tiled GEMM -> SIMT per-row product reduction。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"output_rows_per_CTA": 1, "BN": 32, "K_vector": 256, "grid": [15, 32], "num_warps": 4, "num_stages": 1, "kernels": 1}`。

实施步骤：

1. 同样只覆盖 fp16连续基线形状/连续输出；每CTA负责一个m和连续32个n，grid=(15,32)=480。
2. 一次加载 A[m,k] 的 k=arange(256)，k<160 mask，B[k,n]为[256,32] tile，N列连续；两操作数升fp32，product=a[:,None]*b，再沿axis=0 tl.sum，写32个fp16输出。
3. 4warps、1stage，不用 tl.dot、不启用TF32、不跨CTA求和；保留全部160项。此方案单独比较SIMT归约与Tensor Core映射。

- **预期影响指标（假设）**：目标验证480个小任务的SIMT映射是否适合M=15，观察graph median、register/shared/spills；没有预设 Tensor Core 一定优于该映射。
- **兼容性/正确性风险**：A被不同N tile重读，寄存器中8192元素tile较大，SIMT算力/归约可能明显更慢；这是P2探索而非预期winner。；不同求和树的近零相对误差必须受原阈值约束。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；PTX确认没有 Tensor Core mma、所有32列和160项参与计算；记录编译资源超限/溢出则淘汰，不能改原benchmark。；检查 M=15 的第16行不写出、K=160 全部计算；mm_out 的连续 out 与 strided out 分派、混合 dtype promotion、转置/切片、syrk/streamk/cluster 分派均保留。另用不同种子近零输出检查相对误差。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mm；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### mv

#### P597-R1-MV-O0-ROW — 一行一个 CTA 的整行归约

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_mv`；base_candidate_id `r0_baseline_mv`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`；SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/reduction.md:19`；`Optimization/Memory/gemv.md:89`。
- **目标位置**：mv.py:37-67 loop/reduction；70-88 dispatch。
- **独立变量**：一行一个 CTA 的整行归约。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"rows_per_CTA": 1, "K_vector": 1024, "grid": [160], "num_warps": 4, "num_stages": 1, "kernels": 1}`。

实施步骤：

1. 保留原mv_kernel为stride/dtype/shape fallback；基线CUDA连续fp16 mat[160,1024]、vec[1024]使用新行核。
2. grid=160，每CTA一行，cols=arange(1024)，load mat[row,cols]、vec[cols]升fp32，一次product与tl.sum，最终cast fp16；没有8次K循环。
3. num_warps=4、num_stages=1，输出向量每行只写一次；不靠矩阵缓存或预计算复用输入值。

- **预期影响指标（假设）**：目标把40 CTA/8次K循环替换为160 CTA/单行向量，缩短串行加载累加链；graph median、资源和实际grid。
- **兼容性/正确性风险**：更多vec重读和较大向量可能抵消循环减少；基线2.29376us很短，改善可能在噪声内。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；确认源码 N=160 是输出行、M=1024 是归约长度，避免按参数名交换；逐行检查1024项完整。；与 CPU fp32 参考对比并严格保留 abs<1、rel<1e-2；补充不同种子和消去导致近零输出，禁止利用 abs 阈值宽而省略项；切片矩阵/向量及其他 dtype 继续走原 stride-aware kernel。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mv；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-MV-O1-SPLITK — 四段归约增加独立工作块

- **assigned**：Orchestrator Agent1；priority `P2`；candidate_id `r1_orch1_candidate0_mv`；base_candidate_id `r0_baseline_mv`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`；SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Memory/reduction.md:40`；`Optimization/Utilization/reduction.md:27`。
- **目标位置**：mv.py:70-88 dispatch；新 partial+merge 两核。
- **独立变量**：四段归约增加独立工作块。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"rows_per_CTA": 4, "K_per_split": 256, "split_K": 4, "partial_grid": [40, 4], "merge_grid": [1], "merge_BLOCK": 256, "scratch_bytes": 2560, "num_warps": 4, "kernels": 2}`。

实施步骤：

1. 基线形状fast path：每CTA负责4行x256列，split=0..3，grid=(40,4)=160；每段向量fp32 product/sum，写 partial[4,160] fp32。
2. stage1 4warps、1stage，A与vec从各自split的真实列范围加载；不省略任何列。
3. stage2 单CTA，rows=arange(256)，固定读取四个partial行并fp32相加，row<160 mask，cast fp16；scratch=2560 bytes，每次调用重新分配和完全写入。

- **预期影响指标（假设）**：目标比较160个局部归约任务的并行收益与第二次launch代价；只看两核完整调用graph median，记录scratch写读5120字节。
- **兼容性/正确性风险**：mv本身极短，新增launch很可能更慢；这是与行CTA方案不同的有界实验。；分组相加改变数值顺序；不允许fp16 partial或atomic累加。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查partial布局[split,row]及merge stride；确认CUDA graph/eager每次完整生成partial。；与 CPU fp32 参考对比并严格保留 abs<1、rel<1e-2；补充不同种子和消去导致近零输出，禁止利用 abs 阈值宽而省略项；切片矩阵/向量及其他 dtype 继续走原 stride-aware kernel。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mv；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-MV-O2-ILP4 — 四行共享 vec 的独立累加链

- **assigned**：Orchestrator Agent2；priority `P2`；candidate_id `r1_orch2_candidate0_mv`；base_candidate_id `r0_baseline_mv`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`；SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization / Memory 假设，confidence=low，verified=false。
- **文档来源**：`Compute.md:5-6`；`Utilization.md:2-4`；`Optimization/Memory/gemv.md:74`；`Optimization/Memory/gemv.md:79`。
- **目标位置**：mv.py:51-67，二维acc和8次K循环。
- **独立变量**：明确组合：四条1D独立链+K=256四段，探测ILP/vec复用。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"rows_per_CTA": 4, "K_tile": 256, "K_iterations": 4, "grid": [40], "num_warps": 4, "num_stages": 1, "accumulator_chains": 4, "kernels": 1}`。

实施步骤：

1. 仅对基线连续fp16路径新建CUDA核；每CTA仍4行，grid=40；用四个独立[256] fp32向量acc0..acc3替代二维acc。
2. for start in tl.static_range(0,1024,256)：vec段只load一次并升fp32，随后load四行A的对应段，交错四条tl.fma(a_i,v,acc_i)；禁止在K循环内做水平归约。
3. 循环末分别tl.sum四条acc并一次写四个fp16输出，4warps、1stage；不做phantom越界写、不复制vec、不使用K3 raw/vfwmacc接口。

- **预期影响指标（假设）**：目标验证vec共享与独立乘加链的ILP、减少循环次数；graph median、register/spills、FMA指令及vec加载复用。
- **兼容性/正确性风险**：grid仍40，不能声称解决了SM覆盖；编译器可能已经自动完成同类广播/ILP。；static unroll和4条向量acc可能增寄存器；若IR与baseline无实质区别应如实报告。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查vec每K段一次load、4条acc独立、最终才reduce；仍按原相对误差验证fma舍入变化。；与 CPU fp32 参考对比并严格保留 abs<1、rel<1e-2；补充不同种子和消去导致近零输出，禁止利用 abs 阈值宽而省略项；切片矩阵/向量及其他 dtype 继续走原 stride-aware kernel。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_mv；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### softmax

#### P597-R1-SOFTMAX-O0-ROW — 一行一个 CTA 的稳定 softmax

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_softmax`；base_candidate_id `r0_baseline_softmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`；SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/reduction.md:19`；`Optimization/Memory/layernorm.md:47`。
- **目标位置**：softmax.py:205-263 row-pair核；479-518末维分派。
- **独立变量**：一行一个 CTA 的稳定 softmax。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"rows_per_CTA": 1, "BLOCK_N": 1024, "grid": [1024], "num_warps": 4, "num_stages": 1, "kernels": 1}`。

实施步骤：

1. 在softmax_out的K==1分支加CUDA连续基线形状fp16输入/连续输出fast path；输出dtype仍由half_to_float决定，原dtype检查/resize保留。
2. 新核grid=1024，每CTA一行，BLOCK_N=1024、4warps、1stage；load升fp32，m=max(x)，m=-inf时按原行为置0，e=exp(x-m)，z=sum(e)，out=e/z后cast输出dtype。
3. 每行一次load/store，无中间tensor，不设K3 grid<=256上限；其他尺寸/非末维/空输入/backward保留原实现。

- **预期影响指标（假设）**：目标去掉每CTA8轮row-pair串行链，增加行间并行；graph median、CTA/寄存器/shared/spills。不能声称比现有single-load核减少了输入读趟数。
- **兼容性/正确性风险**：1024 CTA调度成本可能偏高；exp/SFU饱和也可能使增加CTA无益。；必须保留全-inf的NaN，不可用z==0输出0；half_to_float不能被fast path忽略。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查实际CUDA路径grid=1024、新核无pair循环，归一化为稳定fp32 max-subtract。；检查大幅值输入、NaN、全 -inf 的 NaN 结果、混合 -inf；half_to_float=True 的 out 必须 fp32，检查 softmax_out 对象/dtype/resize；非末维、空张量、非连续和 backward 的原分支保留。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_softmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-SOFTMAX-O1-TILE4 — 四行二维 tile 的并行归约

- **assigned**：Orchestrator Agent1；priority `P1`；candidate_id `r1_orch1_candidate0_softmax`；base_candidate_id `r0_baseline_softmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`；SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:2-7`；`Optimization/Utilization/layernorm.md:56`；`Optimization/Memory/layernorm.md:47`。
- **目标位置**：softmax.py:217-263串行pair loop；479-518分派。
- **独立变量**：四行二维 tile 的并行归约。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"TILE_M": 4, "BLOCK_N": 1024, "grid": [256], "num_warps": 4, "num_stages": 1, "layout": "2D row tile", "kernels": 1}`。

实施步骤：

1. 同样只对CUDA末维基线形状与连续输出启用新核；tile为[4,1024]，grid=256、4warps、1stage。
2. rows=pid*4+arange(4)，cols=arange(1024)，一次二维load后逐行axis=1求max、exp、sum与除法，所有中间量fp32；不在设备端逐行for循环。
3. 按原half_to_float选择fp16/fp32输出，保留dtype检查、fallback及all-inf->NaN语义；不沿行轴混合sum/max。

- **预期影响指标（假设）**：目标在256 CTA内利用多个独立行的归约/exp链，比较2D多行向量与串行pair结构；graph median、布局转换/barrier及资源。
- **兼容性/正确性风险**：2D布局可能增加寄存器或跨warp通信，K3旧注释不适用于CUDA但不能保证本方案更快。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；IR中只有axis=1行内归约，没有4行串行loop；与O2同grid但不同kernel结构。；检查大幅值输入、NaN、全 -inf 的 NaN 结果、混合 -inf；half_to_float=True 的 out 必须 fp32，检查 softmax_out 对象/dtype/resize；非末维、空张量、非连续和 backward 的原分支保留。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_softmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-SOFTMAX-O2-PAIR4 — 仅缩小原 row-pair 的行批量

- **assigned**：Orchestrator Agent2；priority `P1`；candidate_id `r1_orch2_candidate0_softmax`；base_candidate_id `r0_baseline_softmax`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`；SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization 假设，confidence=low，verified=false。
- **文档来源**：`Utilization.md:4-7`；`Optimization/Utilization/reduction.md:19`；`Optimization/Utilization/layernorm.md:56`。
- **目标位置**：softmax.py:489-505 tile_m/grid0选择。
- **独立变量**：TILE_M 16 ->4；保持原pair kernel。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。
- **固定配置**：`{"TILE_M": 4, "BLOCK_N": 1024, "grid": [256], "row_pairs_per_CTA": 2, "EVEN": true, "num_warps": 4, "num_stages": 3, "kernels": 1}`。

实施步骤：

1. 保留softmax_kernel_inner_two_pass逐条算术不变，在CUDA基线M=N=1024、fp16且连续输出的guard内，将tile_m固定4，block_n=1024，grid0=256，EVEN=True。
2. 仍为4warps、num_stages=3（baseline编译默认），每CTA只循环2个row-pair，代替原8个；不同时改exp/reduce、cache policy或dtype。
3. 非fast guard继续原tile_m公式和streaming fallback；保留原softmax_out的half_to_float/out检查。

- **预期影响指标（假设）**：目标单变量检验行批量16->4的grid/串行长度权衡；graph median与实际CTA数。与O1同256 CTA，但一个串行2pair，一个2D并行4行。
- **兼容性/正确性风险**：已有pair结构仍有串行链，可能不如ROW/TILE4；改变grid并不直接证明硬件主瓶颈。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；源码diff应主要是CUDA fast guard及tile_m常量；pair kernel计算体保持逐字节不变。；检查大幅值输入、NaN、全 -inf 的 NaN 结果、混合 -inf；half_to_float=True 的 out 必须 fp32，检查 softmax_out 对象/dtype/resize；非末维、空张量、非连续和 backward 的原分支保留。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_softmax；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

### topk

#### P597-R1-TOPK-O0-HIERMAX — 分块十次 argmax 后合并候选

- **assigned**：Orchestrator Agent0；priority `P1`；candidate_id `r1_orch0_candidate0_topk`；base_candidate_id `r0_baseline_topk`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`；SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Utilization / Compute 算法假设，非Judge归因，confidence=low，verified=false。
- **文档来源**：`Compute.md:5`；`Optimization/Utilization/reduction.md:27`；`Optimization/Compute/reduction.md:90`；`Optimization/Memory/reduction.md:40`。
- **目标位置**：topk.py:22-56 wrapper，新CUDA选择stage1/stage2。
- **独立变量**：分块十次 argmax 后合并候选。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。topk_key_contract全部适用。
- **固定配置**：`{"BLOCK": 4096, "stage1_grid": [256], "local_k": 10, "stage1_warps": 4, "merge_vector": 4096, "merge_grid": [1], "merge_warps": 8, "scratch_bytes": 20480, "kernels": 2}`。

实施步骤：

1. 实现topk_key_contract的完整fp16值序与packed key。stage1 BLOCK=4096、grid=256、4warps，原x每块load一次生成4096个keys驻留寄存器。
2. 固定循环10次：best=tl.max(keys)，从best解出原idx，写 scratch[pid,rank] int64；只将该唯一idx对应的key置0，不按value屏蔽所有相等元素。每块保留局部top10。
3. stage2 单CTA、8warps，load 2560个scratch key并pad到4096，重复10次唯一max选择；按降序rank直接写values=x[idx]与int64 indices。
4. scratch共20480 bytes，每次调用重建。一个全局top10元素必在其所属块的局部top10（用同一全序），据此保证候选裁剪精确；非目标情况保留torch.topk。

- **预期影响指标（假设）**：目标用已知两级小k算法比较native总耗时；graph median、两级核时长、int64归约资源及scratch读写。不能声称native使用全排序或原本有多少pass。
- **兼容性/正确性风险**：十轮4096长int64归约可能昂贵；共识mask必须删除唯一idx，重复值/全-inf不能重复选同元素。；有效key必须带valid位，pad key=0不能与-inf竞争；NaN需按共同契约处理。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；用每块候选裁剪的全序性质审查正确性；额外测试top10全落同一块、全重复、全-inf、混合NaN/inf，必须有10个不同有效索引。；验证必须额外满足每行 indices.unique().numel()==k、0<=idx<L、values 与 x.gather 精确一致（NaN 使用 equal_nan）、sorted=True 时有序、与 torch.topk 的值多重集合精确相等（tie 索引可异）。所有相同值、全 -inf、混合 inf/NaN、正负零及少量极大值集中在单块均需测试。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_topk；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-TOPK-O1-HIER_SORT — 分块排序网络裁剪到16候选再归并

- **assigned**：Orchestrator Agent1；priority `P2`；candidate_id `r1_orch1_candidate0_topk`；base_candidate_id `r0_baseline_topk`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`；SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Compute / Utilization 算法假设，非Judge归因，confidence=low，verified=false。
- **文档来源**：`Compute.md:5`；`Optimization/Utilization/reduction.md:27`；`Optimization/Compute/reduction.md:90`。
- **目标位置**：topk.py:56 native fallback前，新sorting-network两级核。
- **独立变量**：局部/合并的选择算法：重复max -> sorting network。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。topk_key_contract全部适用。
- **固定配置**：`{"BLOCK": 4096, "local_keep": 16, "stage1_grid": [256], "merge_items": 4096, "merge_grid": [1], "num_warps": 8, "scratch_bytes": 32768, "kernels": 2}`。

实施步骤：

1. 使用同一fp16完整值序与唯一packed key，但不执行10轮argmax。stage1每CTA4096输入，grid=256、8warps；用Triton tl.sort(keys,descending=True)进行整数key排序。
2. 每块仅将前16个keys存scratch[256,16]（32768 bytes），局部top16必覆盖可能的全局top10；使用tl.gather/受控向量提取，不能写所有4096个排序结果。
3. stage2 单CTA、8warps，4096候选一次tl.sort降序，取前10个keys解idx，gather原x写fp16 values和int64 indices；不在CPU排序、不通过Python .item()获取排序结果。
4. 保留fallback和k=0分支，sorted=False也可返回排序结果。排序key含idx因而各候选全局唯一。

- **预期影响指标（假设）**：目标比较整数排序网络与TK0重复归约的指令/通信权衡及总graph median；该方案并不宣称比native的未知算法复杂度更低。
- **兼容性/正确性风险**：4096路int64 sorting network可能有很高指令/寄存器/shared成本或编译慢；必须记录编译失败/资源并保留baseline。；不能仅排序values而丢失idx，不能用16个重复索引填满候选。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；检查stage1确实只输出16个不同keys、stage2取真实前10；若tl.sort在现有编译器不可用，报告该plan编译失败，不复制外部实现。；验证必须额外满足每行 indices.unique().numel()==k、0<=idx<L、values 与 x.gather 精确一致（NaN 使用 equal_nan）、sorted=True 时有序、与 torch.topk 的值多重集合精确相等（tie 索引可异）。所有相同值、全 -inf、混合 inf/NaN、正负零及少量极大值集中在单块均需测试。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_topk；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

#### P597-R1-TOPK-O2-RADIX16 — fp16全域两级值直方图与确定性tie压缩

- **assigned**：Orchestrator Agent2；priority `P2`；candidate_id `r1_orch2_candidate0_topk`；base_candidate_id `r0_baseline_topk`。
- **current_source**：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`；SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`。
- **bottleneck**：Judge `insufficient_data / null`；本plan假设 Compute / Memory 算法假设，非Judge归因，confidence=low，verified=false。
- **文档来源**：`Compute.md:5`；`Memory.md:1-4`；`Optimization/Utilization/reduction.md:27`；`Optimization/Compute/reduction.md:90`。
- **目标位置**：topk.py:56前的新radix阈值选择、prefix与scatter核。
- **独立变量**：两位8bit radix阈值+prefix选择，完整算法替换。
- **前置条件**：本机现有SM80/Triton环境，完整baseline模块；common_constraints全部适用。topk_key_contract全部适用。
- **固定配置**：`{"chunk": 4096, "partitions": 256, "radix_digits": [8, 8], "bins_per_digit": 256, "hist_shape": [256, 256], "hist_total_bytes": 524288, "count_prefix_arrays_bytes": 4096, "selected_key_bytes": 80, "stages": 8, "reduction_warps": 8, "other_warps": 4, "kernels": 8}`。

实施步骤：

1. 仅fast guard固定L/k/dtype，其余fallback；用共同16位value_key（含NaN、inf、±0），不假设uniform值域/最大值出现频率。chunk=4096，P=256。
2. kernel1：256 CTA、4warps，每块tl.histogram((value_key>>8).to(tl.int32),256)，写high_hist[256,256] int32，所有bin显式写全。
3. kernel2：1 CTA、8warps，读取[256,256] high_hist并axis=0求和256bins，降序cumsum，找唯一h满足count(key_high>h)<10<=count(key_high>=h)，写h和remaining=10-count(>h) GPU标量。
4. kernel3：256 CTA、4warps，重读各4096输入，tl.histogram((value_key&255).to(tl.int32),256,mask=(value_key>>8)==h)，仅high==h的lane参与，写low_hist[256,256]。kernel4：1 CTA、8warps同样聚合，按remaining选择low l，写完整阈值T=(h<<8)|l。
5. kernel5：256 CTA、4warps，重读输入，分别sum(key>T)、sum(key==T)，写cnt_gt[256]、cnt_eq[256]。kernel6：1 CTA、4warps，对两向量作exclusive cumsum，写prefix_gt/prefix_eq与q=sum(cnt_gt)，need=10-q。
6. kernel7：256 CTA、4warps，重读输入，以4096向量内tl.cumsum计算严格大于T的local rank以及等于T的local rank。所有key>T的元素写槽prefix_gt+local_gt-1；等于T且prefix_eq+local_eq<=need的元素写槽q+prefix_eq+local_eq-1。两个区域不交叠，恰好10个槽，每个idx最多写一次。
7. kernel8：1 CTA、4warps，对10个胜者packed keys pad到16后tl.sort降序；解idx并gather原x输出。GPU阈值/计数全留设备，不做CPU同步、不分配数据相关大小buffer、不使用原子无界追加。

- **预期影响指标（假设）**：目标验证16位精确值域radix阈值能否抵消多launch与4次输入扫描；graph median计8核总时间。比较TK0十次长归约与radix/count/scan路径，无精度近似。
- **兼容性/正确性风险**：8次launch很可能占优先级劣势；256x256直方图聚合单CTA可有高寄存器/spill，是本轮明确P2算法对照。；NaN、±0编码、空bin、exclusive prefix及边界rank易错；全重复时也必须精确选全局前10个不同下标。；已静态核对本机Triton3.8.0的tl.histogram(input,num_bins,mask=None)接口；使用mask排除lane，不能用无效值填bin0，也不能传不存在的weights参数。
- **验证方法**：原 benchmark 全部断言、冻结输入哈希、graph/eager 输出逐位一致；按 benchmark_contract 由后续执行角色测量（本次未执行）。；审查阈值不等式确保0<=q<10且q+selected_eq=10；核对scatter每个槽恰写一次和全部输入范围；单独验证all-equal、NaN占比>k及top10集中同块。；记录8个kernel及所有scratch实际初始化；禁止只量最后sort/gather核。；验证必须额外满足每行 indices.unique().numel()==k、0<=idx<L、values 与 x.gather 精确一致（NaN 使用 equal_nan）、sorted=True 时有序、与 torch.topk 的值多重集合精确相等（tie 索引可异）。所有相同值、全 -inf、混合 inf/NaN、正负零及少量极大值集中在单块均需测试。
- **回退方式**：删除/禁用本 plan 的 CUDA fast-path guard，恢复完整 r0_baseline_topk；编译或任一正确性失败直接淘汰该候选，不能在 benchmark 中静默回退来冒充已实现。
- **接受条件**：只有正确性和 API 回归通过、确有目标源码变更且原协议 graph median 改善超过噪声门槛时才可作为性能候选；否则保留 baseline 或标并列。性能改善不等于确认硬件主瓶颈。

## benchmark 契约与交接

- 冻结数据、shape/dtype/stride、属性与哈希逐算子完整保留于 plans.json 的 operator_inputs；原代码/benchmark哈希已静态复核7/7一致。
- 动态构建：原benchmark用importlib从隔离code/<op>.py加载完整模块，Triton首次调用JIT；无单独nvcc工程。保留原导入与fallback，完整单文件候选可复现。
- runner `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/runner.py` SHA256 `e4aaa3c62a7dc6f23853e1188008421550b9a59f45a7cf6907623c6aa83aa1c4`。
- 冻结输入只读，--require-frozen-data；各原benchmark第0-4节保持原样；第5节30s/60s循环由既定runner协议替代，不运行原90s循环。
- GPU0同UUID，CPU affinity 0-7/8线程；5+20预热，100调用/graph，5 replay预热，3x50 event样本；另报eager/e2e。固定地址热重复，无cache flush；该场景容量小于L2不等于实测全L2命中。
- 同算子且原断言+补充API检查通过才排名；relative gap<=max(0.02,2*max(CV))为并列/low；比较block median，独立复测偏差更大则提高门槛。CV是比例不是百分数。
- 补充topk唯一性和API回归是**额外检查**，不改原benchmark、数据和容差；eager/graph NaN额外用例单独以equal_nan验证，不改变正式冻结输入的逐位一致检查。
- 硬件计数器无法取得不阻塞后续执行；编译资源/静态grid只作辅证，不冒称动态occupancy或瓶颈结论。

后续执行命令模板（本次未运行）：

```bash
# 后续执行角色用；本次Analyze未执行。每次只在GPU0串行评测一个pack/算子。
REPO="/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent"
BASE="$REPO/Experiment/PASI-597/baseline"
ORCH=0
CAND="$REPO/Experiment/PASI-597/round1/orch$ORCH/candidate0/code"
EVAL="$REPO/Experiment/PASI-597/round1/orch$ORCH/candidate0/evaluation"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/bin/python3 -u "$BASE/runner.py" \
  --candidate-code-dir "$CAND" --candidate-id-prefix "r1_orch${ORCH}_candidate0" \
  --iteration 1 --ops abs aminmax conv2d mm mv softmax topk \
  --suite-dir "$BASE/source" --data-dir "$BASE/data" --require-frozen-data \
  --runtime-cache-dir "$BASE/cache/flaggems" --output-dir "$EVAL"
```

## rejected_options

- **Kope-mem、kope目录/卡片/SQLite/历史数据库、Iteration旧优化代码、外部历史优化实现**：用户明确禁止；本次只读取当前快照、当轮Profiler/Judge和仓库通用文档，不做经验/记忆记录。
- **RVV/smt/tle.raw_kernel/vfwmacc、TCM、CPU pinning/governor/hugepages作为GPU算子优化**：文档为K3/CPU示例；只迁移tiling、数据复用、ILP、分块归约思想，A100使用标准Triton/CUDA。原实验CPU affinity保留作为测量条件。
- **SM90 block cluster/远程shared/TMA/WGMMA或FP8要求**：目标SM80；不启用mm.py的capability>=9 cluster_remote分支，不引入不受支持指令。
- **放宽容差、fp16部分和/softmax归约、TF32、跳过K项或用输入值分布近似topk**：违反精度/真实计算约束；Compute.md降精度与示例调容差建议在本任务不可采用。
- **abs与其他算子跨benchmark融合、预计算/缓存输入结果或im2col、基于capture/固定seed返回结果**：改变独立API/benchmark或跳过每次真实计算；本任务abs本身已最少一读一写。
- **aminmax再次提出single-load min/max融合；softmax从两次launch合并为一次**：当前aminmax已single-load，softmax two_pass本来就是单launch，属于对现状的重复/误读。
- **topk仅保留每块最大1个、按值屏蔽所有重复、同一最大idx重复返回、固定取10个最大可表示值**：全局top10可能同块；重复值必须提供不同索引，值必须来自真实输入；原benchmark未验unique不能利用。
- **topk无界atomic append缓冲、CPU .item()读阈值再分派**：tie/NaN/全重复输入可能使候选超过容量，CPU同步破坏CUDA graph契约；radix方案使用确定性prefix和固定小输出。
- **照搬K3 grid<=256、BM>=8限制或假设2D tile在A100必慢**：这些仅是当前源码/通用示例中旧CPU经验，不是本轮硬件证据；各CUDA方案需独立验证。
- **以逻辑GB/s、CTA/SM比、GPU测试前后0%快照、eager/graph差值直接确认主瓶颈**：硬件计数器不可用且计时范围不同；Judge正式primary_bottleneck均null，所有方案只是低置信度假设。

## 本次检查与边界

- 静态检查：21个plan_id唯一、每算子3项、每Orchestrator7项；每项有完整基线引用、具体步骤、配置、风险、验证与回退；JSON可解析，report/JSON从同一份计划数据生成。
- 本机Triton语言API只读检查：histogram签名含mask，不含weights；tuple reduce接口和sort符号存在。没有编译/启动GPU kernel，实际资源与性能由后续实现验证。
- 没有可用的本实验失败GPU计划清单，不虚构“已尝试失败”；K3注释只来自当前源码，不读取Iteration或历史库。
- 仅生成本次分析产物。未修改算子/benchmark，未编译或跑benchmark，未调用/联系Kope-mem或其他角色，未读取禁用知识源，未做记忆记录，未提交/推送/创建PR。
- 输出：`Experiment/PASI-597/round1/analyze/report.md` 和 `Experiment/PASI-597/round1/analyze/plans.json`，由Conductor读取并处理对外交付。
