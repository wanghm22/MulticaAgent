# PASI-597：七个 GPU 算子的三轮优化

使用六个既有角色完成三轮 Profiler → Judge → Analyze → 三个并行 Orchestrator → Profiler 流程。
每轮产生 21 份正式新候选，共 63 份；逐算子选胜，下一轮从该胜者的精确源码继续。
第三轮另附一份不参与排名的 aminmax 修复控制；该控制仅做静态检查，未运行 GPU 测量，未据此声称非目标 out 提速。
每个 Orchestrator 组织三个隔离实现 worker。全过程未调用 Kope-mem，未读取 kope、知识卡片或历史经验数据库。
`_flash_attention_forward`、原始 benchmark 和 intro 均未修改。

`Operator/code/` 中的七份交付源码与第三轮选中副本逐字节一致。结果来自 NVIDIA A100 80GB PCIe (SM80)，
Python 3.10.12、PyTorch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0。

## 最终结果

下表的原始版本和最终版本均在第三轮同一时段、同一设备、冻结输入和协议下测量。
单位为每次调用的 CUDA Graph event 中位耗时；比值越大表示最终版本越快。
完整分布、独立复测、噪声界限与选胜依据见 [第三轮报告](round3/profile/report.md) 和 [机器可读汇总](final_summary.json)。

| 算子 | 原始版本 µs | 最终版本 µs | 原始/最终 | 最终候选 | 来源 |
|---|---:|---:|---:|---|---|
| abs | 3.63520 | 3.39968 | 1.069× | `r1_o0_abs` | Orchestrator 0 |
| aminmax | 2.84672 | 2.50880 | 1.135× | `r3_o2_aminmax` | Orchestrator 2 |
| conv2d | 25.37472 | 11.03872 | 2.299× | `r3_o1_conv2d` | Orchestrator 1 |
| mm | 4.59776 | 2.66240 | 1.727× | `r2_o1_mm` | Orchestrator 1 |
| mv | 2.27328 | 2.09920 | 1.083× | `r1_o0_mv` | Orchestrator 0 |
| softmax | 9.71776 | 3.28704 | 2.956× | `r2_o0_softmax` | Orchestrator 0 |
| topk | 84.80768 | 17.00864 | 4.986× | `r3_o0_topk` | Orchestrator 0 |

目标输入除 abs 为 FP32 外均为 FP16，完整 stride 和张量哈希见各轮结果：

| 算子 | 目标用例 |
|---|---|
| abs | `(1024, 1024)` |
| aminmax | `(4096, 256)`，dim=1，keepdim=False，不传 out |
| conv2d | x=`(2,64,32,32)`，weight=`(64,64,3,3)`，bias=`(64,)`；stride=1、padding=1、dilation=1、groups=1 |
| mm | `(15,160) @ (160,1024)` |
| mv | `(160,1024) @ (1024,)` |
| softmax | `(1024,1024)`，dim=-1 |
| topk | `(1048576,)`，k=10，largest=True，sorted=True |

这些结果适用于本次固定形状、热数据、重复 CUDA Graph 回放。它们不代表冷缓存、动态输入或整模型端到端加速。
每次正式测量包含 150 个样本，每个样本平均 100 次 graph 调用，分为 3 块；领先候选与 incumbent 独立复测。
差异落在 max(2%, CV 界限, 独立中位数漂移) 内时保留 incumbent；已验证的接口修复可按预先约定赢得性能并列，不能据此声称提速。

## 逐轮来源

| 算子 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---|---|---|
| abs | `r1_o0_abs` | `r1_o0_abs` | `r1_o0_abs` |
| aminmax | `r1_o1_aminmax` | `r1_o1_aminmax` | `r3_o2_aminmax` |
| conv2d | `r1_o1_conv2d` | `r2_o0_conv2d` | `r3_o1_conv2d` |
| mm | `r1_o0_mm` | `r2_o1_mm` | `r2_o1_mm` |
| mv | `r1_o0_mv` | `r1_o0_mv` | `r1_o0_mv` |
| softmax | `r1_o0_softmax` | `r2_o0_softmax` | `r2_o0_softmax` |
| topk | `r1_o0_topk` | `r2_o0_topk` | `r3_o0_topk` |

每个候选的计划、当前原始输入、修改说明、源码 SHA256 和来源 Orchestrator 均保存在对应轮的 manifest 中。
保留 incumbent 时保留其真实原始来源。所有候选均完成评测尝试；编译或正确性失败会记录并排除选胜。
各轮 coverage 的 expected/tested/failed/untested 清单见 [汇总](final_summary.json)。

## 正确性和证据边界

沿用原 benchmark 的输入、参考计算和数值断言；隔离 harness 仅替换原先等待 perf 挂载的长时间性能循环。
额外检查使用不同种子、小形状、out/in-place/维度等情况；topk 包括有效且唯一索引、精确 gather、重复值、全零、全负数、NaN/inf 等。
最初版本 aminmax 的 small_out 既有问题被单独记录，第二、三轮新候选必须修复，不能使用旧失败豁免。
最终选中版本的额外检查遗留失败：无（限本次检查集合）。

Nsight Compute 因 `ERR_NVGPUCTRPERM` 无法获得动态计数器，见 [原始证据](baseline/logs/ncu.csv)。
静态寄存器、shared memory、spill 和 launch 配置不等于实测利用率、占用率或内存流量；逻辑字节推导的吞吐也不等于 DRAM 带宽。
Judge 的瓶颈判断保持低置信度/insufficient_data，Analyze 按要求直接读当前源码提出可实测假设，流程正常继续。

## 复现与产物

在相同依赖和可用 CUDA GPU 的仓库根目录运行：

```bash
python3 Experiment/PASI-597/reproduce_final.py
```

该入口先核对七份交付源码哈希，再用保存的原始输入逐算子独立执行完整正确性与计时，默认 GPU 0、CPU 0–7、8 个 CPU 线程。
可用 `--ops`、`--gpu`、`--cpu-affinity` 和空的 `--output-dir` 调整执行位置；默认临时目录包含新建 Triton/FlagGems 缓存和全部输出。
其他 GPU 或依赖版本的性能和 fast path 选择需重新验证。

- [基线报告](baseline/report.md)、[基线源码和 benchmark](baseline/source/Operator/)、[冻结输入](baseline/data/)
- [第一轮报告](round1/profile/report.md)、[第二轮报告](round2/profile/report.md)、[第三轮报告](round3/profile/report.md)
- 各轮 `analyze/plans.json`、`orch{0,1,2}/manifest.json` 和 `candidates/` 保存完整计划与 63 份候选
- 各轮 `profile/results.json` 保存全部样本、错误与选胜依据；逐候选日志、worker 快照和静态采集细节保存在 [原始证据归档](raw-evidence.tar.gz)，[索引与 SHA256](raw-evidence-index.json) 可核对每个文件
- [角色运行状态观察](activity-summary.json)、[实验约定](protocol.md)、各轮 `handoff-audit.json` 保存交接核对证据

原始运行命令和记录中的绝对路径保留本机出处；上面的复现入口使用仓库相对布局。
编译缓存、`isolated/` 冗余目录、初步未采用的测量和重复压缩包未提交。

复现最终版本无需解压证据归档。如需检查逐次运行文件，可在仓库根目录执行：

```bash
tar -xzf Experiment/PASI-597/raw-evidence.tar.gz -C Experiment/PASI-597
```
