# PASI-550：七算子三轮 GPU 优化

最终七份源码位于 `Operator/code/`，逐字节等于 Profiler 选中源码；FlashAttention 保持原样。
共生成并完整审计 66 份新候选（三轮分别 24、21、21 份），每轮逐算子择优。失败、撤回或较慢版本均保留；未启动第四轮。

## 同场最原始源码与最终版本对照

本机 A100 80GB PCIe，正式测量使用 GPU0、CPU0–7、OMP/MKL 8 线程。主指标为包含调用、分配和启动开销的总时延；Graph GPU 时间为辅助指标，不能把总时延倍数解释为纯 kernel 加速倍数。

每对版本在同一进程中交错测量五组，轮换算子顺序并反转版本次序；seed=20270101，warmup=50，每组100个样本、每样本20次调用。表中总时延均值来自500个批均值，单位 µs/op；Graph 使用32次操作和10次重放。

| 算子 | 原始总时延 | 最终总时延 | 总时延加速 | 原始 Graph GPU | 最终 Graph GPU | 最终来源 |
|---|---:|---:|---:|---:|---:|---|
| abs | 51.028 | 15.546 | 3.282× | 3.626 | 3.619 | orch0 / 第1轮 |
| aminmax | 36.066 | 21.145 | 1.706× | 2.867 | 3.000 | orch0 / 第2轮 |
| conv2d | 50.540 | 25.470 | 1.984× | 25.378 | 19.297 | orch1 / 第3轮 |
| mm | 40.116 | 20.165 | 1.989× | 3.976 | 3.526 | orch1 / 第1轮 |
| mv | 35.442 | 17.351 | 2.043× | 2.288 | 2.106 | orch1 / 第1轮 |
| softmax | 32.245 | 15.853 | 2.034× | 9.732 | 3.662 | orch1 / 第1轮 |
| topk | 100.970 | 44.614 | 2.263× | 84.872 | 34.128 | orch0 / 第2轮 |

abs 的 GPU 时间基本持平，aminmax 的 GPU 时间略增；它们的主要收益来自调用路径。其余指标只针对给定 benchmark 的 shape、dtype 和输入分布，不推及所有输入或其他 GPU。

## 正确性与测量边界

第三轮统一复核覆盖28份源码，原始用例三组 seed 共84/84通过。21个新候选中19个符合统一扩展资格、2个 conv2d 候选被排除；130次最终交错评价以及70次原始对照的原断言均通过。第三轮仅 conv2d 晋升 CO64 版本，相对本轮起点总时延下降22.78%；其余六项未达到预先约定的可信改善条件，保留准确起点及原来源。

原 benchmark 通过不代表完整 PyTorch API 正确。最终 abs、mm、mv、softmax 保留版本仍有已记录的梯度、逻辑视图或扩展接口限制；统一探针分别记录6、12、9、23项失败（多个探针可能对应同一限制）。完整测试名称及范围见 `verification.json` 和实验包中的最终选型、资格报告。aminmax、conv2d、topk 在本轮必要探针范围内通过，不作全输入正确性保证。

NCU 计数器受 ERR_NVGPUCTRPERM 限制，未填造 DRAM、IPC、stall 或 SM 利用率。主测量结束和原始对照首尾的部分 nvidia-smi 查询超时；原日志及 unavailable_timeout 状态保留。原始对照以同一实际进程、Torch GPU UUID、软件版本、模块哈希、亲和性和相同输入/采样契约核验；另一次成功的测后 GPU/驱动盘点与测中遥测严格区分。没有锁频或独立进程统计显著性主张。

## 每轮选用来源

以下为每一轮结束时实际选中源码的来源与产生轮数，保留项不伪造为当轮新版本。完整 candidate_id、评价ID和 SHA256 在清单及 SQLite 中。

| 算子 | 第1轮结束 | 第2轮结束 | 第3轮结束 |
|---|---|---|---|
| abs | orch0 / r1 | orch0 / r1 | orch0 / r1 |
| aminmax | baseline / r0 | orch0 / r2 | orch0 / r2 |
| conv2d | orch1 / r1 | orch1 / r1 | orch1 / r3 |
| mm | orch1 / r1 | orch1 / r1 | orch1 / r1 |
| mv | orch1 / r1 | orch1 / r1 | orch1 / r1 |
| softmax | orch1 / r1 | orch1 / r1 | orch1 / r1 |
| topk | orch1 / r1 | orch0 / r2 | orch0 / r2 |

## 完整记录与复现

同目录 `PASI-550-evidence.tar.gz` 包含原始源码与说明、全部候选、Profiler 原始样本和失败日志、冻结 harness、复现驱动与实际命令、三轮选择、Judge 报告、Kope SQLite 一致备份及知识卡。编译缓存、pyc、临时 SQLite 日志和嵌套压缩包不纳入；包内索引逐文件列出 SHA256 和明确省略项。

在该 PR 的干净检出目录中，从仓库根目录解包，可恢复原有实验路径：

```bash
tar -xzf Iteration/pasi550/delivery/PASI-550-evidence.tar.gz
python3 kope/query.py 'SELECT operator,iteration,selected_candidate_id,origin,source_iteration FROM selected_source_versions WHERE iteration BETWEEN 1 AND 3 ORDER BY iteration,operator'
```

性能复测使用包内 `round3/profiler` 的实际命令和驱动，保持源码、输入、断言、采样设置和 GPU 排他锁；在独立输出位置保留新结果，不覆盖已有原始证据。环境为 Python3.10、Torch2.14.1+cu126、Triton3.8、FlagGems5.5。
