# PASI-292：七算子三轮优化结果

已完成三轮优化，共实现并评测42个计划候选。七份最终源码均通过未修改的官方 benchmark 构建及正确性断言，附加检查未发现新增回归。每轮分别从正确且可接受的完整实现中择优；没有可靠改善时保留当轮起点。最终代码位于 `Operator/code/`。

| 算子 | 最终版本 | 原始来源 | 原始均值 ms | 最终均值 ms | 直接加速比 |
|---|---|---|---:|---:|---:|
| abs | `r1_abs02` | Agent0 | 4.353155 | 2.164777 | 2.011× |
| aminmax | `r2_am01` | Agent0 | 4.854080 | 2.417323 | 2.008× |
| conv2d | `r3_cv01` | Agent1 | 25.732252 | 11.763412 | 2.187× |
| mm | `r3_mm01` | Agent1 | 1.115815 | 0.472468 | 2.362× |
| mv | `r3_mv_frozen_control` | Agent0 | 0.568331 | 0.507398 | 1.120× |
| softmax | `r1_sf02` | Agent2 | 1.198310 | 0.901344 | 1.329× |
| topk | `r3_tp01` | Agent2 | 13.452757 | 1.622606 | 8.291× |

上表来自最终轮完成选择后的独立参考比较，原始源码绑定提交 `481e7c1cbda80fa594289696837797a4b12cb3ba`。每份源码在独立进程中运行5个真实2秒窗口：abs各3个进程，其余各2个，共30个进程、150个窗口。均值是窗口平均 API 耗时的均值；P95等完整统计见交付归档。未混用历史60秒均值，也未相乘三轮倍率。这是指定 benchmark 用例的实测结果，不是任意输入的性能承诺。

## 最终改动与来源

- abs：Agent0 的输出地址2MiB分带，每个 program 负责互不重叠的输出范围，保留新输出分配及完整首次触页成本。
- aminmax：Agent0 的精确 guard 内16行无mask向量归约，保留通用路径。
- conv2d：Agent1 的每次调用通道布局转换，以及 CO64、CI64 分块；转换成本计入完整 API。
- mm：Agent1 的 int32 边界索引、零填充和 M tile16；保留实际 MICRO16/8/32 与通用回退。
- mv：Agent0 的完整冻结配置控制。它与双累加器计划候选在噪声范围内并列，属于 control/configuration optimization，不能归因于双累加器算法成功。
- softmax：Agent2 的标量倒数再乘法，保留既有接口和回退。
- topk：Agent2 的原生 PyTorch 32分片局部选择与合并；每次调用的选择、分配和合并全部计时。

`selection_history.csv` 保存三轮共21条胜者记录，包括原始 Orchestrator 来源、SHA256、相对当轮新鲜起点的收益、置信度与选择理由。保留起点时继续保留其原候选ID和原始来源。`final_sources_manifest.json` 绑定七份交付源码SHA及直接参考统计。

## 验证与测量边界

环境为 K3 riscv64 CPU、Python3.14.4、Torch2.9.1+debian、Triton3.6.0+spacemit.b0、FlagGems5.0.2。主线程绑定X100核心0–7；SPERT实际工作线程可能绑定A100核心8–15，原生topk使用X100线程，详见逐进程记录。torch threads8/interop1，OMP/MKL/OPENBLAS=8，seed292。

使用 derived short-window protocol：官方输入、5次预热、全部断言、计时循环的真实调用、进度打印与输出存活期保持；辅助harness省去挂载等待，将60秒窗改为5个2秒窗。计入分配、触页、重排、转换及合并。每轮先后测新鲜起点，入围者独立进程复测。最终轮22份源码全部通过官方及有限附加门禁，排名220窗；此前失败候选的日志保留，没有修改候选或放宽断言。

abs的新候选曾从约0.54ms变为2.19ms，单进程低CV不能证明跨进程稳定，因此第二、三轮均保留已有胜者。softmax第三轮约1.7%的候选改善低于漂移门限，保留起点。MV控制与计划候选的相对名次为低置信度并列，独立原始参考比较显示控制相对原始实现约1.12×。

验证范围为原始官方用例与有限特殊值、边界、输出独立性及回退检查，不代表完整API正确性。原始/当前起点已有的abs复数路径、aminmax NaN与部分out用法、conv2d部分字符串参数组合、softmax非连续输入限制均在报告中保留。历史源码注释不作为本次性能依据。

七份胜者各另采10秒perf窗口，cycles、instructions、IPC、L1、通用stall、线程分布及launch META均保留。stat/record受控SIGINT退出码-2原样记录；report/script样本和period对账通过。stat比API窗口额外覆盖约3–30ms，不能据此声称精确每调用计数或CPU占用率。DRAM流量、专属load/store stall、单元利用率和匹配峰值缺失项为null，不给出定量Roofline结论。

## 复现与运行记录

完整附件由Multica PASI-292交付；三个Profiler子任务为PASI-303、PASI-309、PASI-315。最终证据包内的 `reproduction/round1_artifacts.tar.gz`、`round2_artifacts.tar.gz`、`round3_artifacts.tar.gz` 含原始输入、全部候选、官方benchmark、harness、命令、日志、perf数据及各轮复现入口。按原环境解包对应轮次并使用其 `harness/reproduce.sh`；原始benchmark文件未修改。

运行时离线曾中断在线监控，平台自动重试后恢复第三轮交付。已核对22份输入、29个隔离测试目录、220个排名窗口、30个参考进程、7份硬件报告及1279个归档文件，无遗留测试进程。该重试不是第四轮优化；监控CSV如实保留空档，不声称全程在线。详情见证据包中的 `runtime_recovery.json` 和 `agent_activity.csv`。
