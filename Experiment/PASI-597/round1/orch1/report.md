# PASI-602 · PASI-597 第 1/3 轮 GPU 候选

- status: ok
- iteration: 1
- orchestrator: 1
- failed_workers: []

已完成七个独立候选。三个隔离 worker 全部返回。Python 语法和原接口签名检查通过，新增 11 个可启动内核的 12 个配置完成离线 SM80 编译。尚未启动 GPU 内核，正确性、CUDA Graph 回放和性能由 Profiler 验证。Judge 缺少可归因指标，七个优化方向均为低置信度假设。

## candidates[]

源提交 `481e7c1cbda80fa594289696837797a4b12cb3ba`。逐项核对 `baseline/results.json` 的 winner、`round1/analyze/plans.json` 中的分工与 `round1/analyze/report.md`。每份代码均由对应的 `baseline/source/Operator/code/<op>.py` 独立修改。下表相对于本报告目录。完整路径和 SHA256 见同目录 `manifest.json`。

任务指定前缀 `r1_o1`。Analyze 建议的 `r1_orch1_candidate0_<op>` 仅作为 `analyze_candidate_id` 记录，plan_id 和基线均未改变。

| candidate_id | plan_id | base_candidate_id | 完整源码 | worker |
|---|---|---|---|---|
| `r1_o1_abs` | `P597-R1-ABS-O1-PERSIST` | `r0_baseline_abs` | `candidates/abs.py` | `elementwise` |
| `r1_o1_aminmax` | `P597-R1-AMINMAX-O1-BM16` | `r0_baseline_aminmax` | `candidates/aminmax.py` | `elementwise` |
| `r1_o1_conv2d` | `P597-R1-CONV2D-O1-IM2COL` | `r0_baseline_conv2d` | `candidates/conv2d.py` | `linear` |
| `r1_o1_mm` | `P597-R1-MM-O1-SPLITK` | `r0_baseline_mm` | `candidates/mm.py` | `linear` |
| `r1_o1_mv` | `P597-R1-MV-O1-SPLITK` | `r0_baseline_mv` | `candidates/mv.py` | `linear` |
| `r1_o1_softmax` | `P597-R1-SOFTMAX-O1-TILE4` | `r0_baseline_softmax` | `candidates/softmax.py` | `selection` |
| `r1_o1_topk` | `P597-R1-TOPK-O1-HIER_SORT` | `r0_baseline_topk` | `candidates/topk.py` | `selection` |

### 实现、风险及参考示例

示例为仓库根目录下的通用文档，采用分块、数据重排、归约和并行调度思路。实际配置以本轮 SM80 方案为准。

#### abs

连续 FP32 [1024,1024] 用 216 个 CTA 跨步处理 1024 个块。每块 1024 元素，.ca 读、.wb 写。abs 另分配输出，abs_ 复用输入。

每个 CTA 串行处理 4 或 5 块，可能减少并行访存。

参考 `Utilization.md:4-7`、`Optimization/Utilization/elementwise-fused.md:33`、`Optimization/Memory/elementwise-fusec.md:73`。

#### aminmax

连续 FP16 [4096,256] 沿末维每块单次加载 16×256 个元素，256 个 CTA 独立做两次 FP32 行归约，保留 ±∞ 填充值并显式传播 NaN。

较大行块和 NaN 传播可能增加指令与寄存器开销。

参考 `Memory.md:1-4`、`Optimization/Memory/reduction.md:22`、`Optimization/Utilization/elementwise-fused.md:33`。

#### conv2d

在 Conv2d.forward 内按 (ci,kh,kw) 展开带零填充的 FP16 patch[2048,576]，再按 32×32×32 分块执行 18 步 FP32 累加，末尾加一次 bias 并写回 NCHW。保留原 ctx 和 backward。

每次新建 2,359,296 字节 patch，重排和额外访存可能抵消收益。累加顺序改变，需复核边角混合容差。

参考 `Memory.md:1-5`、`Optimization/Memory/gemm.md:105`、`Optimization/Memory/gemm.md:120`、`Optimization/Utilization/gemm.md:74`。

#### mm

mm 与 mm_out 共用五段 split-K。每段覆盖 32 个 K，16×64 输出块屏蔽第 16 行，固定顺序合并 FP32 部分和，最后一次转回 FP16。

307,200 字节临时区和第二次启动有额外开销。分段求和可能影响近零结果的相对误差。

参考 `Utilization.md:4-7`、`Optimization/Utilization/gemm.md:64`、`Optimization/Memory/reduction.md:40`。

#### mv

每个 CTA 计算 4 行、256 列的 FP32 乘积归约。四段覆盖全部 1024 列，单 CTA 按固定顺序合并 160 行，屏蔽尾部。

2,560 字节临时区，第二次启动可能主导总耗时。不同的加法顺序可能影响抵消后的近零值。

参考 `Utilization.md:4-7`、`Optimization/Memory/reduction.md:40`、`Optimization/Utilization/reduction.md:27`。

#### softmax

256 个 CTA 各加载 4×1024 个元素，沿列并行求行最大值、指数和归一化。中间量保持 FP32，支持 half_to_float，保留原后向入口。

二维归约可能增加寄存器与跨 warp 通信成本，需核验全负无穷行及 FP32 输出。

参考 `Utilization.md:2-7`、`Optimization/Utilization/layernorm.md:56`、`Optimization/Memory/layernorm.md:47`。

#### topk

两级 4096 路 int64 降序排序。256 块各保留 16 个唯一键，合并前 10 名，按全局下标直接读取输入值，保留原生返回类型。

32,768 字节临时区。两个排序核各使用 128 个寄存器/线程，编译及排序成本可能较高。需核验重复值和非有限数。

参考 `Compute.md:5`、`Optimization/Utilization/reduction.md:27`、`Optimization/Compute/reduction.md:90`。

## 接口与边界

- 仅对 CUDA 计算能力 8.0、指定形状与 dtype、原始输入连续且输出布局受支持的情况启用新核。所有临时区都在调用内分配并写满。没有新增依赖、输入结果缓存、CPU 取值判定或精度放宽。
- `abs` 和 `abs_` 共享同一内核，需梯度的输入使用原入口。216 个 CTA 中有 160 个处理第 5 块，覆盖所有 1024 个块且无重叠。
- `aminmax` 保留全局归约和原 BM8 分支。目标形状下，out 需为同设备、同类型的两个行缓冲，支持 [4096]、[4096,1] 和空缓冲，按 keepdim 调整形状并返回原对象。其他不匹配的非空尺寸报错以避免越界。BM16 的两次归约显式传播 NaN，可能影响单独归因于块大小的比较。
- `aminmax` 与 `softmax_out` 在目标形状下对非连续输出使用原核写入连续临时区后再复制到目标视图，防止平坦写入覆盖视图间隙。softmax 保留原 dtype、resize 与空输入处理。全负无穷行的归一化保留 NaN。
- `conv2d` 仅匹配 FP16 NCHW [2,64,32,32]、权重 [64,64,3,3]、偏置 [64]、groups=1，且 stride 为二元组或列表，步长、填充和膨胀各为 1。标量 stride、same、valid 和无偏置仍走原实现。原始输入、权重和偏置共用原有的 ctx 保存路径。
- `mm` 的 [15,160]×[160,1024] 和 `mv` 的 [160,1024]×[1024] 分别覆盖 5×32 和 4×256 项。分段结果以 FP32 写入、读取和相加，无原子合并。mm_out 仅在连续、匹配的输出上使用新核。
- `topk` 仅匹配连续 FP16 [1048576]、k=10、末维、largest=True 且不需要梯度的输入。零值同序，NaN 排在正无穷之前。同值以原下标逆序编码到低 32 位，保证不同元素的键唯一。全局前 10 的每一项在本块最多有 9 个前驱，局部保留 16 项足以覆盖。最后从原输入取值。sorted=False 时也可返回降序，k=0 和其余情况沿用原路径。

## 构建与检查

本机为 x86_64、双 NVIDIA A100 80GB PCIe，驱动 575.57.08。Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0。完整单文件由原 benchmark 使用 importlib 加载，首次调用触发 JIT。七份代码统一使用下方 runner 命令构建及评测。

已核验基线、原 benchmark、冻结输入和 runner 的 SHA256。对候选执行 Python compile() 与 AST 比较，确认原有函数和方法签名、原 JIT 内核、后向实现及原启动入口保留，七份源码均有实际代码变更。没有执行运行时 API 或数值测试。

离线检查时设置 `CUDA_VISIBLE_DEVICES=""`，仅取候选中的新增 JIT 定义与依赖常量，按实际参数类型和 constexpr、16 字节指针对齐，使用 `triton.compile(ASTSource(...), target=GPUTarget("cuda", 80, 32))` 生成 cubin。寄存器数来自 cuobjdump，动态共享内存来自编译元数据，均为静态值。检查未覆盖完整模块加载、GPU 启动或其他对齐方式。

| 新内核 / 输出 | warps | stages | 寄存器/线程 | 动态共享内存 B |
|---|---:|---:|---:|---:|
| `_abs_persistent_kernel` | 4 | 1 | 24 | 0 |
| `_aminmax_bm16_kernel` | 4 | 3 | 32 | 32 |
| `_conv2d_im2col_kernel` | 4 | 2 | 31 | 0 |
| `_conv2d_patch_gemm_kernel` | 4 | 2 | 40 | 4096 |
| `_mm_splitk_partial_kernel` | 4 | 2 | 40 | 5120 |
| `_mm_splitk_merge_kernel` | 4 | 1 | 18 | 0 |
| `_mv_splitk_partial_kernel` | 4 | 1 | 25 | 1024 |
| `_mv_splitk_merge_kernel` | 4 | 1 | 16 | 0 |
| `_softmax_tile4_kernel / fp16` | 4 | 1 | 55 | 64 |
| `_softmax_tile4_kernel / fp32` | 4 | 1 | 55 | 4096 |
| `_topk_local_sort_kernel` | 8 | 3 | 128 | 16384 |
| `_topk_merge_sort_kernel` | 8 | 3 | 128 | 16384 |

PTX 中 abs 使用 `.ca.v4.b32` 读取及 `.wb.v4.b32` 写入，mm 局部乘法与 conv2d GEMM 均生成 `mma.sync`。topk 的 Triton IR 显示 64 位移位、低位掩码、反向解码及 int64 索引存储。

## profiler_input

从本实验共享根目录读取 `baseline/source/Operator/benchmark/<op>_benchmark.py` 与 `baseline/data/<op>.pt`。以下命令供 Profiler 串行执行，输出位置可按统一评测安排调整。请使用独立输出目录，避免覆盖基线和候选。

```bash
EXP="/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597"
BASE="$EXP/baseline"
CAND="$EXP/round1/orch1/candidates"
EVAL="$EXP/round1/evaluation/r1_o1"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
TRITON_CACHE_DIR="$BASE/cache/triton" \
taskset -c 0-7 /usr/bin/python3 -u "$BASE/runner.py" \
  --candidate-code-dir "$CAND" --candidate-id-prefix r1_o1 --iteration 1 \
  --ops abs aminmax conv2d mm mv softmax topk \
  --suite-dir "$BASE/source" --data-dir "$BASE/data" --require-frozen-data \
  --seed 20270102 --warmup 20 --graph-batch 100 --blocks 3 --samples 50 \
  --runtime-cache-dir "$BASE/cache/flaggems" --output-dir "$EVAL"
```

以 GPU0、CPU 0–7、8 线程和种子 20270102 复用冻结输入。每个算子预热 5+20 次，每张图 100 次调用，预热回放 5 次，3 组各 50 个样本。主指标为 `measurements.gpu_graph.median`，单位 µs/调用。两阶段算子计入全部阶段。另报 eager 和端到端耗时。

保留原始容差，检查冻结输入的 eager 与 graph 输出逐位相同。对 topk 另查下标范围、10 个下标唯一、gather 精确一致、值多重集与排序，覆盖重复值、同块极值、NaN、±∞ 和 ±0。其他补充检查见清单中的 `profiler_input.checks`。仅在同算子正确性通过后与基线比较。相对差距不超过 max(2%, 2×较大 CV) 按并列或低置信度处理。

仅在共享实验目录交接，外部汇总由 Conductor 处理。未修改基线、提交、推送或创建 PR。
