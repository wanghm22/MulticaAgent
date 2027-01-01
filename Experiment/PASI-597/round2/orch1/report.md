# PASI-597 · 第 2/3 轮 GPU 候选 · Orchestrator 1

status: ok

iteration: 2  
orchestrator: 1  
failed_workers: []

三个隔离 worker 已全部返回。reduction 负责 abs、aminmax，linear 负责 conv2d、mm、mv，selection 负责 softmax、topk。七个候选均从第一轮选定源码独立修改，逐项匹配 Analyze 的分工与基线哈希。没有额外变体。

七份 Python 文件均通过语法和公开接口签名检查，Conv2d 与 softmax 的反向实现保持不变。目标内核的 11 个配置均通过 SM80 离线编译。GPU 上的模块加载、启动、正确性和性能尚待 Profiler 验证。Judge 缺少硬件计数器，本轮优化假设置信度低，未作性能排名。

## candidates[]

下表源码相对本报告所在的 `round2/orch1/`。每份都是可独立加载的完整文件。源文件、基线绝对路径、SHA-256、固定参数和逐项命令均在 `manifest.json`。

| candidate_id | plan_id | base_candidate_id | 完整源码 | 性能改动 | 风险 |
|---|---|---|---|---|---|
| `r2_o1_abs` | `P597-R2-ABS-O1-WARPS2` | `r1_o0_abs` | `candidates/abs.py` | 目标扁平核从 4 改为 2 个 warp。每块仍处理 1024 项，保留 .ca 读、.wb 写和 abs_ 原地调用。 | 每线程处理更多元素，减少 warp 可能削弱对访存延迟的隐藏。 |
| `r2_o1_aminmax` | `P597-R2-AMINMAX-O1-WARPS8` | `r1_o1_aminmax` | `candidates/aminmax.py` | 目标 BM16 × BN256 核从 4 改为 8 个 warp，保留 256 个线程块、3 stages 和两棵传播 NaN 的 FP32 归约树。 | 跨 warp 通信和线程驻留可能受影响。非连续 out 需要额外复制，small_out 仍需实测。 |
| `r2_o1_conv2d` | `P597-R2-CONV2D-O1-BK64` | `r1_o1_conv2d` | `candidates/conv2d.py` | 保留 im2col 和 [2048,576] patch。仅把 GEMM 的 K 步长和宽度从 32 改为 64，9 步覆盖 576 项，保留 FP32 累加、bias 和 NCHW 写回。 | K 分块增大使共享内存和寄存器用量增加，累加分组可能改变舍入。需计入 im2col。 |
| `r2_o1_mm` | `P597-R2-MM-O1-BK64` | `r1_o0_mm` | `candidates/mm.py` | 仅将小矩阵乘的 BK 改为 64。K 从 0、64、128 起步，最后一次两侧仅加载 128 至 159，余下 32 项补零。mm 和 mm_out 共用同一分派。 | 三轮覆盖 192 个槽位，32 个零填充槽位带来额外计算。核对近零结果及最后 32 个有效乘积。 |
| `r2_o1_mv` | `P597-R2-MV-O1-ROWS2` | `r1_o0_mv` | `candidates/mv.py` | 80 个线程块各计算相邻两行，每块加载一次向量并广播，FP32 乘积沿第 1 轴独立求和，再转回 FP16。 | 80 个块少于 108 个 SM，向量复用收益可能被并行度下降和广播开销抵消。 |
| `r2_o1_softmax` | `P597-R2-SOFTMAX-O1-PERSIST216` | `r1_o0_softmax` | `candidates/softmax.py` | 216 个线程块以 216 为步长逐行处理，160 个块各 5 行，其余 56 个块各 4 行。保留逐行 FP32 稳定计算和 half_to_float。 | 块内串行处理 4 或 5 行增加循环依赖，需重点检查第 864 至 1023 行。 |
| `r2_o1_topk` | `P597-R2-TOPK-O1-TREE1024` | `r1_o0_topk` | `candidates/topk.py` | 保留含原索引的 int64 全序键。1024 个块各选 10 项，再由 32 个块各从 320 项中选 10 项，最后从 320 项选取全局前 10 并按原索引回读。每次分配并完整写入 84,480 字节工作区。 | 增加一次启动和中间缓冲。需核对同值、NaN、无穷、带符号零、单块集中及跨组边界的结果与索引。 |

### 兼容性与补丁

AM-OUT-R2 在压缩维度前推导输出形状，校验 out 二元组、dtype、设备和布局。通用路径只从稠密临时结果中移除已归约的维度，再复制到调用者张量。dim=None 按标量或全单例维度写回。匹配形状的视图保留步长，仅差末尾单例维的行缓冲保留原有行间距。目标连续输出直接写入，非连续输出经临时张量复制，无 out 目标仍只启动一次。

在第一轮胜者的副本目录中，先应用 `patches/<operator>.performance.patch`，仅 aminmax 再应用 `patches/aminmax.compatibility.patch`。八份补丁都已用 `patch -p1 --fuzz=0` 重放，七个最终文件与候选逐字节一致。Profiler 可直接加载完整源码。

topk 每个分组都保留相同全序下的前 10 项。若某项被丢弃，同组已有 10 个不同索引排在它前面，因此该项不可能进入全局前 10。零填充键小于包括负无穷在内的所有有效键。每轮仅移除含唯一索引的获胜键，最终按原索引回读输入。

## SM80 离线编译

本机为 x86_64，双 NVIDIA A100 80GB PCIe，驱动 575.57.08。软件为 Python 3.10.12、PyTorch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0。

禁用可见 GPU 后，从各源码提取 Triton JIT 函数、辅助函数及常量，跳过 FlagGems 的运行时装饰器。按源码调用点的参数和 16 字节对齐指针，用 ASTSource 和 ptxas 生成 SM80 cubin。`offline_sm80.json` 保存双方的启动配置、PTX 指令摘要、abs 指令和汇编日志。实际运行时 JIT、启动和资源分配仍由 Profiler 核对。

| 核函数或变体 | 候选 grid | warps / stages | 寄存器/线程（原 → 新） | 共享内存字节/块（原 → 新） |
|---|---|---|---|---|
| `_abs_cuda_flat_kernel` | 1024 | 2 / 1 | 18 → 24 | 0 → 0 |
| `_aminmax_bm16_kernel` | 256 | 8 / 3 | 32 → 28 | 32 → 32 |
| `_conv2d_im2col_kernel` | 1152 | 4 / 2 | 31 → 31 | 0 → 0 |
| `_conv2d_patch_gemm_kernel` | 64 × 2 | 4 / 2 | 40 → 48 | 4096 → 8192 |
| `_mm_o0_smalltile_kernel` | 32 | 4 / 2 | 32 → 46 | 3072 → 6144 |
| `_mv_o0_row_kernel` | 80 | 4 / 1 | 21 → 28 | 16 → 32 |
| `_softmax_sm80_row_kernel · fp16` | 216 | 4 / 1 | 22 → 26 | 16 → 16 |
| `_softmax_sm80_row_kernel · fp32` | 216 | 4 / 1 | 23 → 30 | 4096 → 4096 |
| `_topk_sm80_local_kernel` | 1024 | 4 / 1 | 96 → 32 | 32 → 32 |
| `_topk_sm80_middle_kernel` | 32 | 4 / 1 | 新增 → 25 | 新增 → 32 |
| `_topk_sm80_merge_kernel` | 1 | 8 / 1 | 48 → 24 | 64 → 64 |

所有离线配置的 spill load/store 均为 0 字节。仅 conv2d 未改动的 im2col 具有相同的 PTX 指令摘要。abs 的向量读写仍为 `ld.global.ca.v4.b32` 与 `st.global.wb.v4.b32`。静态资源无法确定吞吐、占用率或端到端耗时。

## profiler_input

使用 `round2/analyze/plans.json`、`round2/analyze/report.md` 和 `round1/profile/winners.json`。源码示例为 `round1/profile/winners/<operator>.py`，契约与检查见仓库的 `Operator/intro/<operator>.md`、`Operator/benchmark/<operator>_benchmark.py` 和实验中的 `round1/profile/smoke_checks.py`。七份 benchmark 均与冻结副本字节一致。

每项与表中对应的第一轮胜者比较。使用冻结输入 `baseline/data/<operator>.pt`，目标种子 20270102、smoke 种子 20270103。保留原参考计算、阈值和精度开关。

| 算子 | 目标与判定标准 |
|---|---|
| abs | FP32 [1024,1024]，绝对误差 < 1e-5，相对误差 < 1e-4，保留原地接口 |
| aminmax | FP16 [4096,256]，dim=1，keepdim=False，两项绝对误差均 < 1e-2 且 min ≤ max。复查 [7,33] 的两个 [7] 预分配输出 |
| conv2d | FP16 [2,64,32,32] × [64,64,3,3] + [64]，stride/padding/dilation 均为 (1,1)，groups=1。逐点绝对误差 ≤ 0.01 + 0.01 × abs(ref) |
| mm | FP16 [15,160] × [160,1024]，绝对、相对误差均 < 1e-2 |
| mv | FP16 [160,1024] × [1024]，绝对误差 < 1，相对误差 < 1e-2 |
| softmax | FP16 [1024,1024]，dim=-1，half_to_float=False。绝对误差和行和偏差均 < 1e-2，输出非负 |
| topk | FP16 [1048576]，k=10，dim=-1，largest=True，sorted=True。值、gather 和排序后值集误差均 < 1e-2，额外检查精确取值、顺序、索引有效且唯一 |

新候选不传已知失败豁免。aminmax 的原 small_out 必须通过，另测 dim=0、-1、None，两个 keepdim 取值，空缓冲，非连续及目标形状输出，核对对象、data_ptr、步长和视图间隙哨兵。conv2d 必须使用元组 stride 命中目标分支，标量 stride 的 smoke 仅验证回退。其余针对性检查见 manifest 的 additional_checks。

GPU0 独占，每个候选单独进程，完整调用包含所有核、临时分配及复制。原预热 5 次，再预热 20 次。每个 CUDA Graph 捕获 100 次调用，预热回放 5 次，3 组各 50 个样本。记录每次调用的中位数、P95、CV、各组中位数、eager 和端到端时间。首测、复测使用不同输出目录，独立保留样本。

在实验目录执行以下命令可复用冻结协议，首次符合条件的 CUDA 调用触发 Triton JIT，无额外扩展构建。以下命令供 Profiler 使用，本次未执行 GPU 测量。

```bash
set -eu
cd /home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597 && mkdir -p round2/validation && RESULTS_DIR=$(mktemp -d "$PWD/round2/validation/orch1.XXXXXXXX") && unset FLAGGEMS_DB_URL
python3 -B -c 'from pathlib import Path; [compile(p.read_bytes(), str(p), "exec") for p in Path("round2/orch1/candidates").glob("*.py")]'
for op in abs aminmax conv2d mm mv softmax topk; do
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRITON_CACHE_DIR="$PWD/baseline/cache/triton" \
    taskset -c 0-7 /usr/bin/python3 -B -u round1/profile/runner.py --ops "$op" --candidate-id r2_o1_${op} --iteration 2 \
    --candidate-code-dir round2/orch1/candidates --suite-dir baseline/source --data-dir baseline/data --require-frozen-data --runtime-cache-dir baseline/cache/flaggems \
    --seed 20270102 --warmup 20 --blocks 3 --samples 50 --graph-batch 100 --output-dir "$RESULTS_DIR/r2_o1_${op}"
done
```
