PASI-597 第 0 轮 GPU 基线；Profiler 子任务 PASI-598。

本目录是实验产物，不是历史知识库。候选和原 benchmark 的逐字节快照在 `source/Operator/`；原 `Operator/code` 和 `Operator/benchmark` 均未修改。没有提交、推送或 PR。仅覆盖 abs、aminmax、conv2d、mm、mv、softmax、topk。

## 本机环境

使用现有 `/usr/bin/python3`，Python 3.10.12、torch 2.14.1+cu126（CUDA runtime 12.6）、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。没有安装/升级依赖。主机 CUDA toolkit/driver 上限是 12.9，不能与 torch 自带 runtime 混为一谈。GPU0 是 A100 80GB PCIe / SM80 / 108 SM；driver 575.57.08。只使用 GPU0，测试串行，CPU affinity 0-7，torch/OMP/MKL 8 线程、interop 1 线程。

`logs/pip-freeze.txt` 是完整依赖清单；`dependency-provenance.json` 包含安装位置与 distribution 元数据；`flag-gems-source-hashes.json` 是实际安装运行库的源文件指纹。没有声称这些精确版本的 wheel 可从某个公共索引重新下载。可直接用本机现有解释器复现；异机还需要相同版本的 torch/Triton/FlagGems 安装介质，重新编译且重测。runtime sources are fingerprinted, not vendored.

## 复现正式基线

在仓库根目录运行（完整压缩包解压后也可令 `BASE` 指向解压的 `baseline` 目录）：

```bash
BASE="$PWD/Experiment/PASI-597/baseline"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/bin/python3 -u "$BASE/runner.py" \
  --suite-dir "$BASE/source" --data-dir "$BASE/data" \
  --runtime-cache-dir "$BASE/cache/flaggems" --require-frozen-data \
  --output-dir "$BASE/reproduce"
```

正式采集使用相同环境变量、`taskset -c 0-7 python3 -u Experiment/PASI-597/baseline/runner.py --require-frozen-data`；默认输出就是本目录。不要把后续运行输出写回原始正式结果。runner 在任何 GPU 测试之前强制设置实验内 `FLAGGEMS_CACHE_DIR`，并移除 `FLAGGEMS_DB_URL` 的继承覆盖。它不会接入之前实验的调优缓存。这里附带的 `cache/flaggems` 是本轮新生成的编译/调优运行缓存；复测、后续轮次应复用它以固定 baseline 的内部 autotune 选择。Triton 编译缓存可再生成。

所有输入以原 benchmark 的 CUDA uniform_ 方式生成，种子 20270102，保存在 `data/<op>.pt`；后续运行必须 `--require-frozen-data`。每个张量的 shape、dtype、stride、原始字节 SHA256 及 `.pt` 文件 SHA256 都在 results.json。加载冻结张量是在原 benchmark 的输入创建之后、原预热之前完成，参考计算与所有断言保持原样。

## 后续候选与共同排名规则

候选目录应包含各算子的 `<op>.py`。支持只评测一个算子：

```bash
BASE="$PWD/Experiment/PASI-597/baseline"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/bin/python3 -u "$BASE/runner.py" \
  --candidate-code-dir /path/to/candidate/code --ops mm \
  --candidate-id-prefix r1_orch0_candidate0 --iteration 1 \
  --suite-dir "$BASE/source" --data-dir "$BASE/data" --require-frozen-data \
  --runtime-cache-dir "$BASE/cache/flaggems" \
  --output-dir "$BASE/../round1/r1_orch0_candidate0"
```

候选以逐字节复制的形式进入该输出目录的 `isolated/<op>/Operator/code`，冻结的原 benchmark 同样复制到对应 `benchmark`。runner 不编辑任何原候选。每个算子一份完整日志；单个算子导入、构建或正确性失败仍继续其余算子。断言失败时的延迟仅供诊断，永不参与排名。

主指标固定为 `measurements.gpu_graph.median`，单位 us/call，越低越好。原 5 次预热保留，额外 20 次，捕获 100 次原算子调用到 CUDA graph，再预热 replay 5 次；3 个 block、各 50 个 CUDA event 样本，每个样本计时一次 graph replay 并除以 100，共 150 个样本/15,000 次调用。graph 输出与 eager 输出逐位一致性也要通过。每个 block 另外收集 50 个单次 eager CUDA event 及 50 个同步端到端 wall-clock 样本，均汇总 mean/median/min/P95/样本标准差/CV，原始样本全部保留。

排名只在**同一算子、同一数据、正确性通过**的候选之间进行。差异 <= max(2%, 2*两候选最大CV) 时标记并列/低置信度，再看 block median 和独立复测偏差；如果复测偏差更大，应提高该噪声界限。不可把一次小差异硬判为胜者。baseline 每个算子只有一个候选，因此无比较性胜出置信度，也没有次优候选。

## 原 benchmark 的差异和范围

第 0-4 节（加载、输入 shape/dtype/range/属性、5 次预热、CPU fp32 参考和原始精度断言）直接执行冻结脚本文本，未重写或放宽断言。第 5 节的 30 秒 perf 等待及 60 秒 Python 循环不执行，替换成上述 GPU graph event、eager event、同步 wall-clock 采样。第 6 节公式显式记录在 runner/JSON。原脚本中的 `python3 Operator/benchmark/<op>_benchmark.py` 是其完整运行命令；本次实际执行的是隔离 runner，不冒称跑过原来的 90 秒等待/循环。

端到端测量包含 Python dispatch、输出分配、kernel launch、GPU 完成与同步；排除输入构造、CPU 参考、JIT/autotune。单次 eager event 之间 GPU 可能等待 Python 发射，因此它也不是纯 kernel latency。用于排名的 graph event 避免这段 Python 发射间隙，包含 graph 中的全部 GPU 工作/内核发射间隙，但排除 replay 的 CPU wrapper 开销。graph timing 是固定地址、热缓存重复场景；所有操作数小于 L2，不模拟冷 HBM 工作集。

逻辑带宽 = 原 benchmark 最小逻辑 I/O 字节数 / graph median；它不是硬件实测 DRAM 流量或带宽。尤其 abs 的逻辑带宽可高于 HBM 标称带宽，因为重复使用 L2。只有 conv2d/mm/mv 的工作量是通常 FMA=2 的算术 FLOPs；aminmax 是比较次数、abs 是逐元素次数、softmax 的 4 次/元素沿用原脚本粗估且把 exp 计作一次，不应直接放在 IEEE FLOP Roofline 上。topk 仅记录输入读取字节数的下界，工作量未知。

## Nsight Compute 原始命令及限制

```bash
BASE="$PWD/Experiment/PASI-597/baseline"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/local/cuda/bin/ncu \
  --nvtx --nvtx-include 'regex:profile_.*/' --target-processes application-only \
  --clock-control none --cache-control none \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
  --section WarpStateStats --section SchedulerStats --section InstructionStats \
  --section LaunchStats --section ComputeWorkloadAnalysis \
  --csv --log-file "$BASE/logs/ncu.csv" \
  --export "$BASE/ncu-baseline" --force-overwrite \
  /usr/bin/python3 -u "$BASE/runner.py" --profile --require-frozen-data \
  --output-dir "$BASE/ncu-run"
```

ncu 2024.3.0 返回退出码 1 / `ERR_NVGPUCTRPERM`。`/proc/driver/nvidia/params` 显示 `RmProfilingAdminOnly: 1`。没有修改驱动/系统权限。该设备权限限制使所有算子的 cycles、instructions、IPC、L1/L2 cache miss/hit、occupancy、SM/tensor utilization、DRAM bytes/bandwidth、load/store/warp stall 等硬件计数器 unavailable。`logs/ncu.csv` 实际保存的是 profiler 错误，不能当作数值 CSV；没有生成 .ncu-rep。该权限探测发生于预检，最终正确性/延迟数据来自隔离后的正式运行。

`launch_metadata` 是实际选择的编译器/launch 配置、register/shared-memory/spill 信息，不是硬件实测 occupancy 或计数器。abs 的动态 pointwise wrapper 和 topk 的 PyTorch 内核没有通过此 LibEntry introspection 暴露配置，明确保持空值。

## 产物与审计

`report.md` / `results.json` 为正式报告；`logs/*.log` 为原始输出；`repeat-validation/` 是正式隔离缓存首次运行的数据，供独立重复性核对；根目录结果是随后使用同一实验缓存的复测。`preliminary/` 是未隔离 FlagGems 内部运行缓存的预检，全部排除正式报告和排名；没有读取 kope 目录、知识卡片或实验历史知识库，也没有调用 Kope-mem。baseline 的首次预检曾让库使用默认内部 autotune 缓存，这一环境隔离问题已纠正并明确保留审计事实。

`source/Operator` 保存候选完整源码、benchmark 和 intro；`source_commit.txt`、SHA256 清单提供准确版本。`cache/flaggems` 是本实验从空目录生成的运行调优配置，供后续相同环境复现。`baseline-artifacts.tar.gz` 打包正式结果、全部日志、完整 runner、原候选/benchmark、冻结输入与本实验运行缓存；不包含可重新生成且体积较大的 Triton 编译缓存。完整附件由 PASI-598 的唯一最终结果评论交付。所有原始代码和 benchmark 的工作树 diff 为空。
