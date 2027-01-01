status: insufficient_data；7/7 项 confidence: low。

所有 primary_bottleneck **仅为待验证主假设，未确证**；不等待补测，交 Analyze 继续。依据 `Judgement.md`：Compute 需执行单元/周期证据，Memory 需 miss、带宽或访存 stall，Utilization 需 IPC、流水线或负载证据；单独低吞吐不能确证。已读对应三类规则文件。

引用相对共享仓库根；P=`Experiment/PASI-597/round2/profile`，W=`Experiment/PASI-597/round2/profile/winners`。依据 P 下 `report.md`、`results.json#/judge_input/<算子>`、`winners.json`、`target-compiler-metadata.json`；七项源码、目标编译 hash、冻结输入 hash 均核对一致，保留上一轮各自胜者。

同 GPU0 A100 80GB PCIe（UUID 尾号 ac9630763afd），108 SM、40 MiB L2，非双卡汇总；同冻结输入、精度与协议。预热25调用、graph预热5次、每次100调用，3×50样本，独立复测150样本；热缓存不flush，未锁频。`Experiment/PASI-597/baseline/logs/` 下的 `ncu.csv`、`ncu-permission.txt` 记录 ERR_NVGPUCTRPERM/RmProfilingAdminOnly=1；本轮无动态计数。理论/持续峰值分母未提供，峰值利用率、IPC、stall比例均 unknown。

下表每行均 status=insufficient_data、confidence=low；时间为 graph median µs。源码位置为 W 下文件及行号，完整来源与 SHA256 见 JSON。

|算子 / candidate_id|primary_bottleneck 假设|µs|evidence_for|evidence_against|当前源码|
|---|---|---:|---|---|---|
|abs / r1_o0_abs|Memory|3.39968|8 MiB逻辑I/O，0.125 abs-op/B，2467.47逻辑GB/s|热工作集小于L2；无饱和/miss证据，调度下限未排除|`abs.py:36`|
|aminmax / r1_o1_aminmax|Utilization|2.50880|256 CTA/108 SM=2.37；短归约|842.45逻辑GB/s亦可由缓存限制；无IPC|`aminmax.py:189`|
|conv2d / r2_o0_conv2d|Utilization|13.67040|GEMM仅128 CTA；11.045 TFLOP/s；本轮延迟降26.24%|两阶段时间未知；patch流量未计，Compute/Memory未排除|`conv2d.py:354`、`:372`|
|mm / r2_o1_mm|Utilization|2.66240|32 CTA最多覆盖29.63% SM；1.846 TFLOP/s|静态上界不是实测利用率；加载等待未排除|`mm.py:578`|
|mv / r1_o0_mv|Utilization|2.08896|160 CTA/108 SM=1.48；0.157 TFLOP/s|0.993 FLOP/B也支持访存解释；无动态证据|`mv.py:73`|
|softmax / r2_o0_softmax|Utilization|3.27680|1 warp/CTA，本轮延迟降10.36%|1280逻辑GB/s不能排除缓存；SFU忙度未知|`softmax.py:448`|
|topk / r2_o0_topk|Utilization|18.46272|local/merge为256/1 CTA，本轮延迟降31.81%|未拆时间，merge占比未知；整数吞吐限制未排除|`topk.py:28`、`:72`|

逻辑GB/s不是实测DRAM带宽，CTA/SM不是occupancy，零spill不是动态利用率。conv2d的2.25 MiB patch至少增加一次写读，逻辑I/O由598144变为5316736 B，强度由252.44降至28.40 FLOP/B（仍非实测）；不能据原强度认定Compute。abs/aminmax/softmax的work不是标准FLOPs；topk工作量未知。收益只证明候选更快，不证明当前瓶颈。

missing_metrics / Analyze输入：权限允许时按同条件补逐kernel时间、IPC/issue-active、执行单元忙度、L2/DRAM bytes与峰值比例、主要stall及SM负载。abs优先查缓存/访存；aminmax查归约依赖；conv2d拆patch/GEMM；mm/mv查小网格与调度间隙；softmax查SFU/归约；topk拆local/merge。以上按 Memory.md/Utilization.md 对应信号验证，不重试权限失败、不等待测量。

Analyze须以上表W源码为基线，保留原精度断言及 `P/smoke_checks.py` 全部用例。abs保留原地语义；aminmax保留NaN、dim/keepdim/out，其small_out仍失败，新候选必须通过；conv2d混合容差0.01+0.01×|ref|、violations=0；mm保留尾部mask/out；mv保留FP32归约；softmax保留稳定归一化、half_to_float/out；topk保留精确值集合、唯一合法索引、gather、排序及NaN/inf/重复值边界。逐项数值约束、反证和最少补测指标见 `judgements.json`。
