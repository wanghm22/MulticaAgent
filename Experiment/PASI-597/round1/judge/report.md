status: **insufficient_data**  
delivery_status: **complete**；round: **1/3**；blocking: **false**

七个当前 winner 均通过原正确性断言，但缺少硬件计数器及可用 Roofline ceiling，无法确认 Compute / Memory / Utilization 主瓶颈。已覆盖全部算子并给出 Analyze 输入；按任务约定直接继续 Analyze，不等待补测。

`primary_bottleneck: null` 表示证据不足而弃判，不是第四种分类或“混合”。单独的 `hypothesis.primary_bottleneck` 仅为待验证方向；所有归因 confidence 均为 low。`evidence_for` 中的数值仅支持该假设，不能当作已确认分类。topk 的输入不足以优先选出一个方向，因此也不强填假设。

## 一致性与证据边界

共享仓库根（文件定位用）：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。以下引用均相对该根。源码提交：`481e7c1cbda80fa594289696837797a4b12cb3ba`。

依据 `Experiment/PASI-597/baseline/report.md`、`results.json` 的 `winner_candidate_id` / `judge_input` / `candidates`、原始硬件日志，以及根目录 `Judgement.md`。Judge 逐算子重算原始 graph 样本 median，核对当前 `Operator/code`、源码快照、实际隔离副本的 SHA256 完全相等；benchmark 快照和冻结 `.pt` 文件哈希也一致。7/7 的 winner、正确性、复测输入与所选配置一致。各算子只有一个 baseline，无跨候选胜出置信度。

同一 GPU0：A100 80GB PCIe，UUID `GPU-833ea238-61de-fb95-99d0-ac9630763afd`，108 SM、40 MiB L2；双卡主机仅测 GPU0。Python 3.10.12 / torch 2.14.1+cu126 / Triton 3.8.0 / FlagGems 5.5.0，CPU affinity 0-7、8 threads。5+20 次预热；100 调用/graph、5 replay 预热、3×50 个 event 样本；固定输入/输出地址热重复，无 cache flush。独立复测最大 median 偏移 0.444441%。

硬件证据：`Experiment/PASI-597/baseline/logs/ncu.csv` 实际是错误日志，退出码 1 / `ERR_NVGPUCTRPERM`；`logs/ncu-permission.txt` 为 `RmProfilingAdminOnly: 1`。这次权限探测来自预检，仅用于证明计数器不可用，不用于正式候选性能比较。正式 `results.json#/hardware_profiling/measured_metrics` 全部为 null。nvidia-smi 的测试前/后快照不是 kernel SM 利用率；其中 0% 不能用于归因。

已读 `Compute.md`、`Memory.md`、`Utilization.md`。其中 CPU/RVV/prefetch.r/governor 等具体建议不直接移用于 A100；也不将源码中旧 K3 经验注释当作本实验硬件事实。

## Judgement.md 规则逐项比对

| 类别 | 规则依据 | 本轮能否确认 |
|---|---|---|
| Compute | `Judgement.md:3-6`：FLOPs/峰值、执行单元/周期、指令下界与吞吐 | 不能：无匹配精度/管线峰值、动态执行单元、周期/指令数据；低 useful TFLOP/s 不单独证明 Compute。 |
| Memory | `Judgement.md:8-11`：cache miss、带宽饱和且计算低、load/store stalls | 不能：这些硬件计数器均缺失；逻辑 bytes/time 不等于 DRAM bytes/time。 |
| Utilization | `Judgement.md:13-17`：IPC、依赖/分支/结构 stall、执行单元空闲、多核负载不均 | 不能：部分已选 launch 能推导小 grid，但无动态 IPC/stall/逐 SM 负载，不能确认它是主要瓶颈。 |

因此三类规则在每个算子上的硬件验证状态均为 unverified；JSON 保留逐算子的 `rule_evaluation`。这里的“未观测”不等于“该现象不存在”。

## 数值汇总

| 算子 / candidate_id | status / primary_bottleneck | 待验证主方向 | graph median µs | CV % | logical GB/s | work/logical byte |
|---|---|---|---:|---:|---:|---:|
| abs / `r0_baseline_abs` | insufficient_data / null | Memory（low） | 3.645440 | 0.766240 | 2301.123569 | 0.125000 |
| aminmax / `r0_baseline_aminmax` | insufficient_data / null | Memory（low） | 2.867200 | 0.652899 | 737.142837 | 0.992248 |
| conv2d / `r0_baseline_conv2d` | insufficient_data / null | Utilization（low） | 24.965119 | 0.151878 | 23.959188 | 252.439118 |
| mm / `r0_baseline_mm` | insufficient_data / null | Utilization（low） | 4.577280 | 0.223372 | 79.348434 | 13.533040 |
| mv / `r0_baseline_mv` | insufficient_data / null | Utilization（low） | 2.293760 | 0.981651 | 143.889507 | 0.992825 |
| softmax / `r0_baseline_softmax` | insufficient_data / null | Utilization（low） | 9.707520 | 0.134713 | 432.067510 | 1.000000 |
| topk / `r0_baseline_topk` | insufficient_data / null | 未选择（low） | 84.705276 | 0.037994 | 24.758222 | 不可用 |

公式：logical GB/s = logical bytes / (median µs × 10⁻⁶) / 10⁹；work/logical byte = useful work / logical bytes。conv2d/mm/mv 的 FMA=2，useful throughput 分别为 6.048236 / 1.073826 / 0.142857 TFLOP/s；conv2d 不计 bias add。abs 是 abs 操作，aminmax 是比较估计，softmax 是每元素 4 次粗估且 exp 只计一次，不能拿后三者匹配算术/Tensor 峰值。topk 只给读输入字节下界，work 未知。

峰值计算利用率、HBM/L2 带宽利用率、基于实测 DRAM bytes 的算术强度、IPC、stall 构成全部保持 null。逻辑 I/O 容量小于 L2 只是容量相容，graph 中多输出缓冲及其他数据会影响驻留，未测 hit rate 不能声称全命中。单 kernel CTA/108 的上界是几何推导，不是动态 occupancy/SM 利用率，也不覆盖不同 graph 节点可能重叠的情况。

## abs

- status: `insufficient_data`；candidate_id: `r0_baseline_abs`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Memory`。低工作/字节比提示优先检查缓存层数据供给与访存效率；未证实 HBM 或 L2 饱和。
- 当前源码：`Operator/code/abs.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/abs.py`；SHA256：`545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`。
- 入口/关键位置：`Operator/code/abs.py:25`、`Operator/code/abs.py:31`。
- 实际路径：`abs -> pointwise_dynamic(abs_func) -> tl.abs`。动态 pointwise wrapper 未暴露实际 grid、register、shared-memory；不能从空 launch_metadata 推断零个 kernel。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/0`；原始输出 `Experiment/PASI-597/baseline/logs/abs.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/abs_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 1,048,576 次 abs / 8,388,608 逻辑 bytes = 0.125 abs-op/byte；3.645440 µs 对应 2301.123569 逻辑 GB/s。仅支持低工作量的数据路径假设。

**evidence_against / 冲突与限制**

- 没有任何缓存 miss、实测 DRAM/L2 带宽或 load/store stall；Judgement.md 的 Memory 信号均未观测。
- 逻辑 I/O 为 8 MiB，设备 L2 为 40 MiB，且固定地址热重复；容量相容不等于证明命中，2301.123569 GB/s 不能当作 HBM 带宽或峰值利用率。
- graph 3.645440 µs 与 eager 71.680002 µs 是不同计时范围，不能用其差值证明 graph 内 GPU Utilization 瓶颈；短 kernel 调度开销仍可能重要。

**missing_metrics 与最少补测**

实际 grid/每 kernel duration、DRAM/L2 吞吐与命中率、SM 管线吞吐及主要 stall；用对应 ceiling 区分缓存带宽和短 kernel 调度。

缺失分组：memory、compute、utilization、ceilings、timeline（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Memory。读取当前动态 pointwise 路径，先核对 launch 几何与缓存层数据流；Memory 只作为检查优先级，不能凭 2301 GB/s 宣称 HBM 饱和。

必须保持的正确性约束：

- 连续 CUDA fp32 [1024,1024]，返回同 shape/dtype 的逐元素绝对值；输入不被 out-of-place abs 修改。
- CPU torch.abs 参考：max_abs_err < 1e-5；max_rel_err < 1e-4，分母 clamp_min(1e-8)。
- 当前观测：`{"max_abs_err": 0.0, "max_rel_err": 0.0}`；原断言全部通过。

验证/推翻条件：若 DRAM/L2 均未接近相应 ceiling 且 pipeline/launch 等待占主导，放弃 Memory 假设；若内存通路接近 ceiling 且 load/store stall 占主导，才提高该分类置信度。

规则/方向参考：Memory.md:1-4 的数据供给、连续访问与 tiling 原则；具体是否适用由 CUDA 测量决定。

## aminmax

- status: `insufficient_data`；candidate_id: `r0_baseline_aminmax`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Memory`。读取整张量后双归约的低工作/字节比提示检查数据供给；缓存带宽与归约调度尚无法区分。
- 当前源码：`Operator/code/aminmax.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`；SHA256：`a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`。
- 入口/关键位置：`Operator/code/aminmax.py:61`、`Operator/code/aminmax.py:148`、`Operator/code/aminmax.py:243`。
- 实际路径：`aminmax -> aminmax_single_kernel`。BM=8、BN=256、4 warps，ceil(4096/8)=512 CTA；512/108=4.740741 CTA/SM 的工作量比，不是 474% occupancy。29 registers/thread、16 shared bytes/CTA、0 compiler spills。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/1`；原始输出 `Experiment/PASI-597/baseline/logs/aminmax.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/aminmax_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 2,113,536 逻辑 bytes、2,097,152 次比较估计、0.992248 comparison/byte；2.867200 µs，737.142837 逻辑 GB/s。
- 实际已选 single kernel：29 registers/thread、16 shared bytes/CTA、0 compiler spills；512 CTA 的推导不支持像 mm 那样的全网格不足一轮，但也不能证明带宽瓶颈。

**evidence_against / 冲突与限制**

- 约 2.016 MiB 逻辑 I/O 远小于 40 MiB L2；热重复下 737.142837 GB/s 不能解释为 HBM 饱和。
- 没有 load/store stall、L2 吞吐、比较指令管线和 IPC；2.867200 µs 也可能受归约依赖或短 kernel 调度限制。
- 0 compiler spills 仅排除已报告的编译 spill，不能证明高动态利用率。

**missing_metrics 与最少补测**

L2/DRAM throughput 与 hit rate、比较/归约指令管线吞吐、IPC/scoreboard/barrier stall；必要时核对每 SM active 与 occupancy。

缺失分组：memory、compute、utilization、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Memory。以当前 single-load kernel 为输入，区分内存供给与归约执行/调度成本；原源码中的 K3 历史性能注释不能作为这次 A100 的证据。

必须保持的正确性约束：

- 连续 CUDA fp16 [4096,256]，dim=1、keepdim=False，返回两个 fp16 [4096] 张量；保留 fp32 归约与掩码 +/-inf identity 语义。
- CPU fp32 torch.aminmax 参考：min_abs_err < 1e-2、max_abs_err < 1e-2，所有 min <= max；相对误差只是报告值，没有新增阈值。
- 当前观测：`{"max_abs_err": 0.0, "max_rel_err": 0.0, "min_abs_err": 0.0, "min_rel_err": 0.0}`；原断言全部通过。

验证/推翻条件：内存通路不饱和而归约/依赖或发射受限则推翻 Memory；512 CTA 本身不保证这些资源有效利用。

规则/方向参考：Memory.md:1-4 的访存效率原则，辅以 Utilization.md:2-5 的依赖与调度检查。

## conv2d

- status: `insufficient_data`；candidate_id: `r0_baseline_conv2d`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Utilization`。当前 launch 工作块不足覆盖全部 SM，优先验证并行度与循环流水线利用率。
- 当前源码：`Operator/code/conv2d.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`；SHA256：`a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`。
- 入口/关键位置：`Operator/code/conv2d.py:72`、`Operator/code/conv2d.py:132`、`Operator/code/conv2d.py:430`、`Operator/code/conv2d.py:666`。
- 实际路径：`conv2d -> Conv2d.forward -> conv2d_forward_kernel`。已选 tile=(64,32,32)，4 warps、2 stages；grid=(ceil(2048/64),ceil(64/32),1)=(32,2,1)，64 CTA/108 SM=0.592593。92 registers/thread、6144 shared bytes/CTA、0 compiler spills；源码循环 3*3*ceil(64/32)=18 次。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/2`；原始输出 `Experiment/PASI-597/baseline/logs/conv2d.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/conv2d_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 实测所选 tile 与固定 shape 推导 64 CTA，单个 kernel 同时最多覆盖 64/108=59.259259% 的 SM（仅几何上界，不是实测 SM 利用率）。
- 150,994,944 useful FLOPs / 24.965119 µs = 6.048236 TFLOP/s；92 registers/thread、18 次 K/空间循环提示需核对 active warps、依赖与 tensor 发射。

**evidence_against / 冲突与限制**

- 252.439118 useful FLOPs/逻辑 byte 偏高，但实际 DRAM/L2 bytes 与 tensor 利用率未知；局部 tensor 饱和或重复/跨步加载都可解释部分时间。
- 23.959188 逻辑 GB/s 不能排除带宽或延迟瓶颈；92 registers/thread 不等于存在 spill，已报告 spills=0。
- 64 CTA 是由实测配置和源码推导，缺少运行时逐 SM 负载、IPC、stall 与峰值，不能定量证明其是主要耗时原因。

**missing_metrics 与最少补测**

确认 grid 与每 SM active/eligible warps、IPC/stall，同时测 tensor-pipe 与 DRAM/L2 吞吐；补与 fp16 输入/fp32 累加管线匹配的 ceiling。

缺失分组：utilization、compute、memory、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Utilization。从当前 forward 的 tile/grid 和 18 次循环检查可用并行度、地址计算与 tensor 流水线；由 Analyze 提出小范围、可验证的 CUDA 方案，不继承 CPU/RVV 建议。

必须保持的正确性约束：

- CUDA fp16 x=[2,64,32,32]、weight=[64,64,3,3]、bias=[64]；stride=(1,1)、padding=(1,1)、dilation=(1,1)、groups=1；输出 fp16 [2,64,32,32]，保留 bias 与边界 padding 语义及 fp32 累加。
- CPU fp32 torch.conv2d 参考：所有元素 |out-ref| <= 0.01 + 0.01*|ref|，violations == 0；不能替换成单独 max_abs_err < 0.01。
- 当前观测：`{"max_abs_err": 0.015445709228515625, "max_rel_err": 0.010220126248896122, "violations": 0, "total": 131072, "atol": 0.01, "rtol": 0.01}`；原断言全部通过。

验证/推翻条件：若 active SM 的 tensor 或内存通路已达对应可用 ceiling 且主导时间，需转向 Compute/Memory；仅增大 CTA 数而无显著收益不能验证本假设。

规则/方向参考：Utilization.md:2-5 的 ILP、流水线及负载分配；Compute.md:2-4 的 RVV/降精度建议不直接适用。

## mm

- status: `insufficient_data`；candidate_id: `r0_baseline_mm`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Utilization`。少量 CTA 与 K padding 降低有用工作并行度，优先核对启动几何和资源利用。
- 当前源码：`Operator/code/mm.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/mm.py`；SHA256：`ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`。
- 入口/关键位置：`Operator/code/mm.py:69`、`Operator/code/mm.py:126`、`Operator/code/mm.py:424`、`Operator/code/mm.py:575`。
- 实际路径：`mm -> general_mm -> mm_kernel_general`。已选 BM=16、BN=64、BK=256，4 warps、4 stages；grid=ceil(15/16)*ceil(1024/64)=16 CTA，16/108=0.148148。K 有效比例 160/256=62.5%，M 有效比例 15/16=93.75%，合计有用 tile 工作比例 58.59375%（源码级估计，非指令计数）；106 registers/thread、122880 shared bytes/CTA、0 compiler spills。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/3`；原始输出 `Experiment/PASI-597/baseline/logs/mm.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/mm_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 实测配置推导仅 16 CTA/108 SM=14.814815% 单 kernel 同时覆盖上界；主计时 4.577280 µs，useful throughput 1.073826 TFLOP/s。
- BK=256 对 K=160 有 37.5% 的 K 槽位补零，M tile 的有效行比例 93.75%；shared=122880 B/CTA、registers/thread=106。资源/padding 是检查线索，不是动态 occupancy 结果。

**evidence_against / 冲突与限制**

- 没有 achieved occupancy、IPC、tensor 或 DRAM/L2 throughput；无法确定几何不足、管线启动还是内存延迟哪项主导 4.577280 µs。
- 13.533040 FLOPs/逻辑 byte 与 79.348434 逻辑 GB/s 不能直接放到未知 ceiling 的 DRAM Roofline。
- spills=0；不能因 106 个寄存器声称已发生 spilling，或用 shared bytes 独自计算实测 occupancy。

**missing_metrics 与最少补测**

grid/每 SM active 与 eligible warps、occupancy/IPC/主 stall、tensor 利用率、DRAM/L2 吞吐；核对 padding 后实际指令和 pipeline 时长。

缺失分组：utilization、compute、memory、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Utilization。保留当前 winner 源码并检查 16 CTA、BK=256 相对 K=160 的有用工作比例及 120 KiB shared/CTA；用冻结输入验证任何几何调整，不能将低 TFLOP/s 单独标为 Compute。

必须保持的正确性约束：

- CUDA fp16 [15,160] @ [160,1024] -> fp16 [15,1024]；保留 fp32 累加、M/K 边界 mask 和完整 K=160 求和。
- CPU fp32 torch.mm 参考：max_abs_err < 1e-2 且 max_rel_err < 1e-2，分母 clamp_min(1e-3)。
- 当前观测：`{"max_abs_err": 0.007404327392578125, "max_rel_err": 0.0012516974238678813}`；原断言全部通过。

验证/推翻条件：若对应 tensor 或内存通路饱和主导而调度空闲不主导，应改判；增加 CTA 或减少 padding 的收益必须超过本实验噪声门槛才支持假设。

规则/方向参考：Utilization.md:2-5 的并行度/依赖/调度原则；第 7 行寄存器建议需要 spill/occupancy 实测支持。

## mv

- status: `insufficient_data`；candidate_id: `r0_baseline_mv`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Utilization`。小 grid 与串行 K 分块可能限制利用率，需与低算术强度的数据供给限制区分。
- 当前源码：`Operator/code/mv.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/mv.py`；SHA256：`65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`。
- 入口/关键位置：`Operator/code/mv.py:37`、`Operator/code/mv.py:50`、`Operator/code/mv.py:70`。
- 实际路径：`mv -> mv_kernel`。源码 N=输出行数160、M=归约长度1024；BLOCK_N=4、BLOCK_M=128，8 warps、3 stages；grid=ceil(160/4)=40 CTA，40/108=0.370370；归约方向 1024/128=8 次循环。28 registers/thread、32 shared bytes/CTA、0 compiler spills。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/4`；原始输出 `Experiment/PASI-597/baseline/logs/mv.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/mv_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 实测配置与 shape 推导 40 CTA，单 kernel 同时 SM 覆盖上界 37.037037%；8 次归约循环，2.293760 µs，0.142857 useful TFLOP/s。

**evidence_against / 冲突与限制**

- 0.992825 FLOPs/逻辑 byte 也提示 Memory 的可能性；143.889507 逻辑 GB/s 不能排除 L2/DRAM 延迟或带宽限制。
- 2.293760 µs 非 kernel 分解计时，短 kernel 的 graph 调度成本可能显著；40 CTA 和 8 次循环不能代替 IPC/stall。
- 28 registers/thread、spills=0 无法支持高寄存器压力主导的说法；同步端到端 CV=217.356% 不用于 GPU 主指标判定。

**missing_metrics 与最少补测**

kernel duration/launch 间隙、每 SM active/eligible warps/IPC/stall，并同时采集 L2/DRAM throughput；计算 ceiling 应匹配实际 FP32 乘加管线，不能套 FP16 Tensor 峰值。

缺失分组：utilization、memory、compute、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Utilization。读取 BLOCK_N=4 表示输出行、BLOCK_M=128 表示归约长度的实际映射，检查并行度与依赖，同时保留 Memory 竞争解释；不能按参数名字误判矩阵维度。

必须保持的正确性约束：

- CUDA fp16 matrix=[160,1024]、vector=[1024] -> fp16 [160]；保留 fp32 累加与全部 1024 项求和。
- CPU fp32 torch.mv 参考：max_abs_err < 1（原阈值）且 max_rel_err < 1e-2，分母 clamp_min(1e-3)。
- 当前观测：`{"max_abs_err": 0.00742340087890625, "max_rel_err": 0.00040904246270656586}`；原断言全部通过。

验证/推翻条件：若内存吞吐/scoreboard 等待主导则偏向 Memory；若调度已充分而计算管线饱和，则考虑 Compute。

规则/方向参考：Utilization.md:2-5 的依赖与负载分配；Memory.md 的连续数据供给作为竞争解释。

## softmax

- status: `insufficient_data`；candidate_id: `r0_baseline_softmax`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`Utilization`。每 CTA 顺序处理多行、总 grid 偏小，优先验证归约依赖与发射利用率。
- 当前源码：`Operator/code/softmax.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/softmax.py`；SHA256：`981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`。
- 入口/关键位置：`Operator/code/softmax.py:205`、`Operator/code/softmax.py:217`、`Operator/code/softmax.py:489`、`Operator/code/softmax.py:522`。
- 实际路径：`softmax -> softmax_out -> softmax_kernel_inner_two_pass`。TILE_M=16、BLOCK_N=1024、EVEN=True，4 warps；grid=ceil(1024/16)=64 CTA，64/108=0.592593；每 CTA 8 轮 row-pair。32 registers/thread、16 shared bytes/CTA、0 compiler spills。kernel 名的 two_pass 不代表两次 CUDA launch。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/5`；原始输出 `Experiment/PASI-597/baseline/logs/softmax.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/softmax_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 实际选择 inner_two_pass，固定 shape 推导 64 CTA/108 SM=59.259259% 单 kernel 同时覆盖上界；每 CTA 8 轮 row-pair；主计时 9.707520 µs。
- 4,194,304 逻辑 bytes / 9.707520 µs = 432.067510 逻辑 GB/s；已报告 32 registers/thread、0 spills，首先检查行级依赖/调度，而非假定 spill。

**evidence_against / 冲突与限制**

- exp/归约管线利用率和 stall 未测；SFU/算术执行限制仍可能成立。原脚本 4 次/元素粗估不是可匹配 Tensor 或 FP32 峰值的 IEEE FLOPs。
- 4 MiB 逻辑 I/O 与 40 MiB L2、热重复场景不能证明实际命中率，也不能用 432.067510 GB/s 证明带宽不饱和。
- 64 CTA 不等于硬件实测 occupancy；源码中的旧 K3 启动上限说明不构成 A100 性能事实。

**missing_metrics 与最少补测**

实际 64 CTA 与每 SM active/eligible warps、IPC、归约/scoreboard/barrier stall，同时测 exp/SFU/相关管线及 L2/DRAM throughput。

缺失分组：utilization、compute、memory、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 Utilization。从实际 inner_two_pass 与每 CTA 8 轮行对处理检查并行度/依赖，忽略旧 intro 对 inner 路径的描述；由 Analyze 提出能保持稳定归一化的验证方案。

必须保持的正确性约束：

- CUDA fp16 [1024,1024]，dim=-1、half_to_float=False -> 同 shape fp16；保留稳定 max-subtract、fp32 中间归约及完整行归一化。
- CPU fp32 torch.softmax 参考：max_abs_err < 1e-2，max|row_sum-1| < 1e-2，所有输出 >=0；max_rel_err 仅报告不作新增断言。
- 当前观测：`{"max_abs_err": 9.539071470499039e-07, "max_rel_err": 0.00048673164565116167, "sum_err": 2.9325485229492188e-05}`；原断言全部通过。

验证/推翻条件：若 SFU/算术或内存管线饱和解释主要时间，而每 SM 调度不是限制，则放弃 Utilization 假设。

规则/方向参考：Utilization.md:2-5 的依赖、流水线与负载分配；Compute.md 的执行吞吐需实测，不能通过放宽精度规避约束。

## topk

- status: `insufficient_data`；candidate_id: `r0_baseline_topk`；primary_bottleneck: `null`；confidence: `low`；secondary_bottleneck: `null`。
- 待验证主假设：`null`。现有证据不能在 Compute、Memory、Utilization 中优先选择一个；先分解 native kernel 工作。
- 当前源码：`Operator/code/topk.py`；准确快照：`Experiment/PASI-597/baseline/source/Operator/code/topk.py`；SHA256：`7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`。
- 入口/关键位置：`Operator/code/topk.py:22`、`Operator/code/topk.py:43`、`Operator/code/topk.py:56`。
- 实际路径：`topk -> torch.topk CUDA native（当前 wrapper 不是 Triton radix-select）`。launch_metadata 为空，kernel 名称/数量/grid/临时存储均未知；不能声称单 kernel、radix pass 数或线程负载。
- 测量证据：`Experiment/PASI-597/baseline/results.json#/candidates/6`；原始输出 `Experiment/PASI-597/baseline/logs/topk.log`；正确性快照 `Experiment/PASI-597/baseline/source/Operator/benchmark/topk_benchmark.py`。

**evidence_for（仅支持待验证方向）**

- 无可支持单一主方向的硬件证据；只保留总计时与正确性事实。

**evidence_against / 冲突与限制**

- 84.705276 µs、CV=0.037994%、复测差=0.036278% 说明总耗时可重复，不说明瓶颈类别。
- 2,097,152 bytes 只是读输入下界，未含临时读写、反复扫描和输出；24.758222 逻辑 GB/s 不能证明低实际带宽利用率或 Memory。
- work_per_call、instructions、kernel 数、IPC、分支、SM 负载全部未知；不能因 k=10 或 wrapper 调用 torch.topk 就判 Compute/Utilization。

**missing_metrics 与最少补测**

首先取得 native kernel 时间线（名称、调用数、grid/block、duration）；针对占时最大的 kernel 采集指令/相关管线吞吐、DRAM/L2 bytes 和 stall/IPC，再决定其余补测。

缺失分组：timeline、utilization、memory、compute、ceilings（指标定义与命令见末节；JSON 内含该算子的完整命令）。补测为可选后续工作，不阻塞 Analyze。

**analyze_input**

主瓶颈未确认；待验证方向为 未选择。直接读当前 torch.topk wrapper；按 L=1048576、k=10 的任务规格提出低置信度可验证方案时，不预设 native 算法或主要瓶颈。必须保留 values/indices/gather/重复值和 sorted 语义。

必须保持的正确性约束：

- CUDA fp16 [1048576]，k=10、dim=-1、largest=True、sorted=True；返回 fp16 values[10] 与 int64 indices[10]，索引有效且指回实际元素。
- CPU fp32 torch.topk 参考：values max_abs_err < 1e-2；gather_err < 1e-2；降序排序后的值集合 set_err < 1e-2。重复值允许不同合法索引，不要求与 CPU ref_indices 逐项相同；保持 top-k 及 sorted 语义。
- 当前观测：`{"max_abs_err": 0.0, "max_rel_err": 0.0, "gather_err": 0.0, "set_err": 0.0}`；原断言全部通过。

验证/推翻条件：暂无主假设可证伪。获得 native kernel 分解后，依据 Judgement.md 的三类信号选择且仅选择一个主瓶颈。

规则/方向参考：Judgement.md 三类规则均保留；Compute.md/Memory.md/Utilization.md 只能作为后续数据支持后的检查方向。

## 共用 Analyze 约束与可选补测

- 复用 baseline/data/<op>.pt 的冻结输入、相同 GPU UUID、版本、热缓存/固定地址协议和实验内 autotune cache；不得换 shape、dtype 或放宽断言。
- 正确性必须通过原 benchmark 全部断言，graph 输出与 eager 逐位一致；不能缓存结果、按固定种子硬编码输出或跳过实际计算。
- 性能主指标保持 CUDA graph event median us/call：5+20 次预热，100 调用/graph，5 次 replay 预热，3*50 样本。
- 只在同算子正确候选间比较；相对差 <= max(2%, 2*双方最大CV) 标并列/低置信度，并考虑 block medians 与独立复测。
- 当前判断仅覆盖给定 benchmark 前向调用；不将其推广为所有 shape/dtype/backward 的实测结论。

最少缺失指标按判断需要逐步采集：

- `memory`：每 kernel 实际 DRAM read/write bytes、duration、DRAM 吞吐/可用峰值比例；L1/L2 hit/miss、L2 吞吐及对应 ceiling；load/store 与 long/short scoreboard stall 占比。Judgement.md:8-11 要求缓存、带宽或 load/store stall 证据；逻辑 bytes/time 不能替代。
- `compute`：SM/Tensor/FP32/SFU 等实际相关执行管线 active/throughput；cycles、executed instructions、指令类别；有依据的最少工作量或指令数。Judgement.md:3-6；低有用工作吞吐不能单独证明 Compute。
- `utilization`：同口径 SM/SMSP instructions 与 cycles 或直接 IPC；active/eligible/issued warps、achieved occupancy；pipeline stall 构成：依赖、barrier、分支、结构冲突、not selected；每 SM 活跃周期/工作分布与 grid/block/每 kernel duration。Judgement.md:13-17；静态 CTA 数不是动态 occupancy，仍需区分计算/访存墙。
- `ceilings`：同设备、时钟、精度和实际执行管线的理论峰值依据；相同条件下持续计算、HBM 与 L2 带宽 ceiling 或可信 pct_of_peak 计数器。输入仅给出型号/SM 数/时钟快照，没有可用 Roofline ceiling；FP16 Tensor 峰值不能用于 abs/minmax/exp 或 FP32 mv。
- `timeline`：实际 kernel 名称、调用数、grid/block 和每 kernel GPU duration；graph replay 与 eager 对应关系及热缓存状态。分离 kernel 工作与调用间隙；topk 需要所有 native kernel，abs 动态 wrapper 未暴露 launch 元数据。

以下以 mm 为例，其他算子的完整命令位于 `judgements.json#/judgements/<index>/recommended_measurement_command`。这些命令没有由 Judge 执行；当前权限不变时仍会失败，不请求等待权限、不修改驱动设置。补测应使用新的输出目录。

```bash
# 仅建议，Judge 未运行；需已有合法性能计数器访问权限。
# 从共享 MulticaAgent 仓库根目录执行，使用新的输出目录，勿覆盖 baseline。
BASE="$PWD/Experiment/PASI-597/baseline"
FOLLOWUP="$PWD/Experiment/PASI-597/round1/profiler_followup/mm"
mkdir -p "$FOLLOWUP"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/local/cuda/bin/ncu \
  --nvtx --nvtx-include 'profile_mm/' --target-processes application-only \
  --clock-control none --cache-control none \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
  --section WarpStateStats --section SchedulerStats --section InstructionStats \
  --section LaunchStats --section ComputeWorkloadAnalysis \
  --csv --log-file "$FOLLOWUP/ncu.csv" --export "$FOLLOWUP/ncu-report" \
  /usr/bin/python3 -u "$BASE/runner.py" --profile --ops mm \
  --suite-dir "$BASE/source" --candidate-code-dir "$BASE/source/Operator/code" \
  --data-dir "$BASE/data" --require-frozen-data \
  --runtime-cache-dir "$BASE/cache/flaggems" --output-dir "$FOLLOWUP/runner"
```

测量口径注意：原 runner 的 `--profile` 在 `runner.py:188-195` 只对预热后的单次 eager 调用加 NVTX；主指标的 graph 在 `runner.py:196-218`。上述补测先获得 eager kernel 分解，不能直接将其 bytes/cycles 除以 graph median。需确认 kernel 配置、缓存驻留和执行序列匹配，并补充 graph replay 对应的计数器/时间线，才可确定本任务主指标的硬件瓶颈。对 topk 必须收集该范围内全部 native kernel，先按 GPU duration 定位主要耗时。

## 交付与校验

- `Experiment/PASI-597/round1/judge/report.md`：本报告。
- `Experiment/PASI-597/round1/judge/judgements.json`：七条结构化记录、source SHA256、逐项规则、原观测摘要、缺失指标、补测命令和 Analyze 输入。
- 输入 `results.json` SHA256：`453bd843f173b1ec08ea3c2d8efb64fc4203689721ad847972448d42708d5fc9`；`Judgement.md` SHA256：`538d6f70a44a86b8f33fdab5d2e5a1c39005fbe8b72ca6624e764fc5e985ea67`。其他输入指纹见 JSON `input_sha256`。
- 本轮只生成 Judge 产物；未执行 benchmark/优化、未改算子或断言、未提交/推送/创建 PR。未访问 kope 目录、卡片、SQLite 或历史经验库，未调用/联系其他 Agent，未作记忆记录。
