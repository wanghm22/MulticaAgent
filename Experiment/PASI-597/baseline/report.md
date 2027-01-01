status: **ok**

iteration: **0**。七个候选均构建/启动成功，并通过原 benchmark 的全部精度断言；每个算子只有一个 baseline，不进行跨算子的胜负比较。

benchmark_source: `source/Operator/benchmark/{op}_benchmark.py`，原始第 0–4 节直接执行；未执行第 5 节的 30 秒等待/60 秒循环。精度条件保持原样，详见 `README.md`。

源码提交：`481e7c1cbda80fa594289696837797a4b12cb3ba`。原代码、benchmark、intro 与快照逐字节一致，工作树原代码/benchmark diff 为空。

## environment

采集 UTC：`2027-01-01T21:06:01Z`。GPU0 `NVIDIA A100 80GB PCIe`，UUID `GPU-833ea238-61de-fb95-99d0-ac9630763afd`，SM80 / 108 SM / 40 MiB L2；双卡主机仅使用 GPU0。driver 575.57.08，主机 CUDA 12.9，torch runtime CUDA 12.6。

Python 3.10.12 / torch 2.14.1+cu126 / Triton 3.8.0 / FlagGems 5.5.0 / NumPy 2.2.6。没有安装或升级依赖。CPU 为双 AMD EPYC 9654；`taskset -c 0-7`，OMP/MKL/torch 8 线程，interop 1。完整版本与硬件快照位于 `logs/pip-freeze.txt`、`logs/lscpu.txt`、`logs/nvidia-smi-before.txt` / `logs/nvidia-smi-after.txt`。没有更改 GPU clock/power 设置。

## 采样条件与主指标

随机种子 20270102；冻结 CUDA 生成的原始输入，逐张量及文件 SHA256 保留在 JSON。预热：原 5 次 + 20 次；graph 捕获 100 次调用，额外 replay 5 次预热。主指标是 CUDA graph event median us/call；3 block × 50 样本 = 150 样本，每个样本是 100 次调用的均摊时间。另有 eager event 和同步端到端耗时各 150 样本。P95 线性插值，标准差为样本标准差（ddof=1）。全部原始样本/分 block 统计在 results.json。

固定地址、热缓存重复场景，无 cache flush。graph GPU 输出与 eager 逐位相同。eager event 包含 GPU 等待 Python dispatch 的间隙；同步端到端包含分配、Python dispatch、launch、GPU 完成和同步，均排除 CPU 参考与 JIT/autotune。

独立正式重复运行使用相同冻结输入、相同本实验生成的调优缓存，所有输入及已选 launch 配置一致；7/7 再次通过正确性，最大 median 偏移 0.4444%。`repeat-validation/results.json` 保存首次隔离运行，根目录结果来自随后复测。

## 每个候选：正确性、构建与输入

| candidate_id | 输入（均连续） | dtype | 构建/正确性 | 原断言与观测 |
|---|---|---|---|---|
| `r0_baseline_abs` | [1024,1024] | fp32 | 成功 / 通过 | abs <1e-5 / rel <1e-4；实际 0 / 0 |
| `r0_baseline_aminmax` | [4096,256], dim=1, keepdim=False | fp16 | 成功 / 通过 | min/max abs 均 <1e-2 且 min≤max；实际均 0 |
| `r0_baseline_conv2d` | x=[2,64,32,32], w=[64,64,3,3], b=[64]; stride/pad/dilation=1, groups=1 | fp16 | 成功 / 通过 | 逐元素 abs≤0.01+0.01×abs(ref)；违反 0/131072；max abs=0.01544571 |
| `r0_baseline_mm` | [15,160] @ [160,1024] | fp16 | 成功 / 通过 | abs<1e-2 / rel<1e-2 (分母≥1e-3)；0.007404327 / 0.001251697 |
| `r0_baseline_mv` | [160,1024] @ [1024] | fp16 | 成功 / 通过 | abs<1 / rel<1e-2 (分母≥1e-3)；0.007423401 / 0.0004090425 |
| `r0_baseline_softmax` | [1024,1024], dim=-1 | fp16 | 成功 / 通过 | abs<1e-2、行和误差<1e-2、非负；实际 9.539071e-07 / 2.932549e-05 / 通过 |
| `r0_baseline_topk` | [1048576], k=10, dim=-1, largest/sorted=True | fp16 | 成功 / 通过 | 值/gather/排序值集合误差均<1e-2；实际全 0 |

以上是原脚本自己计算并打印的判据；没有正确性失败被隐藏。conv2d 原判据是混合容差，所以 max absolute error >0.01 并不代表失败。topk 源码实际上调用 `torch.topk`，不是 Triton radix-select；softmax 实际为 `softmax_kernel_inner_two_pass`，不能使用 intro 中已过时的内核路径描述。

## 统计结果

### 主指标 CUDA graph event

| 算子 | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---:|---:|---:|---:|---:|---:|---:|
| abs | 150 | 3.64639 | 3.64544 | 3.61472 | 3.65568 | 0.02794 | 0.7662 |
| aminmax | 150 | 2.87413 | 2.86720 | 2.85696 | 2.87744 | 0.01877 | 0.6529 |
| conv2d | 150 | 24.98237 | 24.96512 | 24.94464 | 25.04704 | 0.03794 | 0.1519 |
| mm | 150 | 4.57918 | 4.57728 | 4.56704 | 4.58752 | 0.01023 | 0.2234 |
| mv | 150 | 2.30003 | 2.29376 | 2.29376 | 2.30400 | 0.02258 | 0.9817 |
| softmax | 150 | 9.70704 | 9.70752 | 9.69728 | 9.71776 | 0.01308 | 0.1347 |
| topk | 150 | 84.70886 | 84.70528 | 84.63360 | 84.76672 | 0.03218 | 0.0380 |

### 单次 eager CUDA event

| 算子 | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---:|---:|---:|---:|---:|---:|---:|
| abs | 150 | 76.86827 | 71.68000 | 65.53600 | 92.26240 | 27.69230 | 36.0257 |
| aminmax | 150 | 55.64416 | 50.68800 | 47.10400 | 68.24960 | 22.67740 | 40.7543 |
| conv2d | 150 | 84.27520 | 77.82400 | 74.75200 | 93.74720 | 33.99988 | 40.3439 |
| mm | 150 | 54.92736 | 51.20000 | 48.12800 | 63.59040 | 15.81366 | 28.7901 |
| mv | 150 | 49.62987 | 47.10400 | 44.03200 | 61.54240 | 11.24034 | 22.6483 |
| softmax | 150 | 50.05995 | 45.05600 | 43.00800 | 58.11200 | 22.26390 | 44.4745 |
| topk | 150 | 108.98773 | 106.49600 | 104.44800 | 109.56800 | 15.58736 | 14.3019 |

### 同步端到端 wall-clock

| 算子 | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---:|---:|---:|---:|---:|---:|---:|
| abs | 150 | 71.67676 | 66.53050 | 63.17000 | 73.84705 | 47.82860 | 66.7282 |
| aminmax | 150 | 46.84607 | 46.25200 | 44.77400 | 50.58355 | 1.91752 | 4.0932 |
| conv2d | 150 | 77.90933 | 76.78000 | 74.82800 | 81.74550 | 5.74323 | 7.3717 |
| mm | 150 | 49.50859 | 48.39500 | 46.55700 | 54.49460 | 5.50405 | 11.1174 |
| mv | 150 | 54.49328 | 43.23750 | 41.77000 | 49.56705 | 118.44454 | 217.3562 |
| softmax | 150 | 46.14442 | 45.87100 | 44.81400 | 47.69500 | 0.96621 | 2.0939 |
| topk | 150 | 110.29062 | 110.21850 | 108.95700 | 111.56100 | 0.70415 | 0.6385 |

正式整进程 wall time（含导入/输入处理等） 22.4571 s；每个算子的完整阶段耗时保留为 `total_operator_wall_seconds`。

## 硬件计数器与 launch 元数据

`ncu` 2024.3.0 已实际尝试，退出码 1，错误 `ERR_NVGPUCTRPERM`；驱动 `RmProfilingAdminOnly: 1`。因此所有候选的 cycles、instructions、IPC、L1/L2 misses/hit rates、DRAM bytes/bandwidth、SM/tensor 利用率、occupancy、load/store/warp stalls 均 **unavailable**。没有生成 .ncu-rep，也没有伪造计数器。错误原文在 `logs/ncu.csv`；完整命令和采样范围见 `README.md`。CPU perf 不是 GPU 硬件计数器，未用于替代。

| 算子 | 已选择配置/实际路径 | registers/thread | shared bytes/CTA | spills |
|---|---|---:|---:|---:|
| abs | pointwise_dynamic abs；LibEntry introspection 不暴露 | unavailable | unavailable | unavailable |
| aminmax | `aminmax_single_kernel {}；源码 BM=8, BN=256, warps=4, grid=512` | 29 | 16 | 0 |
| conv2d | `conv2d_forward_kernel {'num_warps': 4, 'num_stages': 2, 'num_ctas': 1, 'BLOCK_NI_HO_WO': 64, 'BLOCK_CO': 32, 'BLOCK_CI': 32}` | 92 | 6144 | 0 |
| mm | `mm_kernel_general {'num_warps': 4, 'num_stages': 4, 'num_ctas': 1, 'BLOCK_M': 16, 'BLOCK_N': 64, 'BLOCK_K': 256, 'IS_FP64': False, 'MICRO_M': 0, 'MICRO_K': 0, 'MICRO_N': 0}` | 106 | 122880 | 0 |
| mv | `mv_kernel {'num_warps': 8, 'num_stages': 3, 'num_ctas': 1, 'BLOCK_M': 128, 'BLOCK_N': 4}` | 28 | 32 | 0 |
| softmax | `softmax_kernel_inner_two_pass {}；源码 TILE_M=16, BLOCK_N=1024, EVEN=True, warps=4, grid=64` | 32 | 16 | 0 |
| topk | torch.topk CUDA native；LibEntry introspection 不暴露 | unavailable | unavailable | unavailable |

此表是编译器/launch 元数据，不是硬件实测 occupancy 或动态利用率。

## judge_input：逻辑 I/O 与推导吞吐

| 算子 | 逻辑 bytes/call | 工作量/call | 工作/byte | 推导 GB/s | 推导 T work/s |
|---|---:|---:|---:|---:|---:|
| abs | 8388608 | 1048576 | 0.125000 | 2301.12357 | 0.287640 |
| aminmax | 2113536 | 2097152 | 0.992248 | 737.14284 | 0.731429 |
| conv2d | 598144 | 150994944 | 252.439118 | 23.95919 | 6.048236 |
| mm | 363200 | 4915200 | 13.533040 | 79.34843 | 1.073826 |
| mv | 330048 | 327680 | 0.992825 | 143.88951 | 0.142857 |
| softmax | 4194304 | 4194304 | 1.000000 | 432.06751 | 0.432068 |
| topk | 2097152 | unavailable | unavailable | 24.75822 | unavailable |

全部是最小逻辑 I/O / 主指标 median 推导值，**不是硬件 DRAM 带宽**。conv2d/mm/mv 以 FMA=2 计算算术 FLOPs；abs 是逐元素 abs 次数；aminmax 是 min/max 比较估计；softmax 采用原脚本 4 次/元素的粗估（exp 计一次）；后面三种不是可直接放到算术 Roofline 的 IEEE FLOPs。topk bytes 仅含读输入下界，未包含输出/临时存储；工作量未知。未测机器持续峰值，不以静态规格冒充实测 Roofline ceiling。

完整 `judge_input` 保留单位、原始样本、冻结输入哈希、配置、采样条件和逐项不可用指标。它允许后续 Judge 明确判断哪些量尚不能从现有数据确定。

## winner_candidate_id 与置信度

| 算子 | winner_candidate_id | 相对 baseline 提升 | 相对次优提升 | 独立复测 median 偏移 % |
|---|---|---:|---|---:|
| abs | `r0_baseline_abs` | 0%（自身） | 不适用，无第二候选 | 0.2817 |
| aminmax | `r0_baseline_aminmax` | 0%（自身） | 不适用，无第二候选 | 0.0000 |
| conv2d | `r0_baseline_conv2d` | 0%（自身） | 不适用，无第二候选 | -0.0410 |
| mm | `r0_baseline_mm` | 0%（自身） | 不适用，无第二候选 | -0.2232 |
| mv | `r0_baseline_mv` | 0%（自身） | 不适用，无第二候选 | -0.4444 |
| softmax | `r0_baseline_softmax` | 0%（自身） | 不适用，无第二候选 | 0.0000 |
| topk | `r0_baseline_topk` | 0%（自身） | 不适用，无第二候选 | 0.0363 |

选择依据：同一算子唯一 baseline，正确性通过；没有宣称与其他候选比较后胜出。采样重复性良好不等于比较性胜出置信度。后续候选相对差异 <= max(2%, 2×双方最大CV) 时标并列/低置信度；若独立复测波动更大则提高界限，并检查 block medians。

## 原始命令与 artifacts

正式采集原始命令：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRITON_CACHE_DIR="$PWD/Experiment/PASI-597/baseline/cache/triton" taskset -c 0-7 python3 -u Experiment/PASI-597/baseline/runner.py --require-frozen-data > Experiment/PASI-597/baseline/logs/runner-console.log 2>&1
```

每个候选的原完整 benchmark 命令 `python3 Operator/benchmark/<op>_benchmark.py` 与实际隔离命令均写入 JSON；不冒称运行过原 30s 等待/60s CPU 循环。ncu 原始命令、复现/后续轮次命令见 `README.md`。

准确共享引用：`Experiment/PASI-597/baseline/report.md`、`results.json`、`runner.py`、`README.md`、`logs/<op>.log`、`data/<op>.pt`、`source/Operator/code/<op>.py`（每份完整代码 SHA256 见 JSON）。工作目录根为问题描述提供的共享 `MulticaAgent` 检出。

完整交付压缩包：`Experiment/PASI-597/baseline-artifacts.tar.gz`，随最终结果评论附上，包含源码、runner、冻结数据、正式/复测/预检日志与实验内新生成的 FlagGems 运行缓存。Triton 编译缓存可再生成，不打包。

审计：最初预检让库使用默认内部 autotune cache；这些计时在 `preliminary/`，不参与正式报告/排名。正式结果已使用全新实验内缓存重测。没有访问 kope 目录、知识卡片或历史实验知识数据库，没有调用 Kope-mem，没有启动下一角色。
