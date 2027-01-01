# PASI-615 · 第 3 轮 Orchestrator 1

`status: ok`　`iteration: 3`　`orchestrator: 1`　`failed_workers: []`

七份候选均从对应的第二轮胜者独立修改。三个隔离 worker 已返回，分组为 abs + aminmax、mm + mv + conv2d、softmax + topk。分工与 Analyze 发布版一致。没有额外候选。

Python 编译、原函数签名、改动范围、补丁回放和 SM80 目标内核离线编译均通过。GPU 启动、运行时 JIT、正确性、smoke 和计时均为 `not_run`，由 Profiler 串行执行。瓶颈证据不足，所有收益假设均为低置信度。

## candidates[]

候选、差异和离线检查文件相对 `Experiment/PASI-597/round3/orch1/`。每项完整路径、基线 SHA-256、固定配置、运行命令均在 `manifest.json`。

| candidate_id | plan_id | base_candidate_id | 完整源码 |
|---|---|---|---|
| `r3_o1_abs` | `P597-R3-ABS-O1-WARP1` | `r1_o0_abs` | `candidates/abs.py` |
| `r3_o1_aminmax` | `P597-R3-AMINMAX-O1-WARPS2` | `r1_o1_aminmax` | `candidates/aminmax.py` |
| `r3_o1_conv2d` | `P597-R3-CONV2D-O1-QPBK64` | `r2_o0_conv2d` | `candidates/conv2d.py` |
| `r3_o1_mm` | `P597-R3-MM-O1-WARPS2` | `r2_o1_mm` | `candidates/mm.py` |
| `r3_o1_mv` | `P597-R3-MV-O1-PAIRHALVES` | `r1_o0_mv` | `candidates/mv.py` |
| `r3_o1_softmax` | `P597-R3-SOFTMAX-O1-PERSIST432W1` | `r2_o0_softmax` | `candidates/softmax.py` |
| `r3_o1_topk` | `P597-R3-TOPK-O1-LOCAL2048` | `r2_o0_topk` | `candidates/topk.py` |

### abs

保持 1024 个 CTA、每块 1024 项、1 stage 和 .ca/.wb，将连续 FP32 路径由 4 个 warp 改为 1 个。保留 abs 与 abs_ 两种入口。 每线程寄存器由 18 增至 42，可能限制并发访存。

源码 SHA-256 为 `9cf1006e2d03c2ae58701ae426b560c08c6cb4e9ff7dd812e81a9d2336accf4c`。参考 `Utilization.md`、`Optimization/Memory/elementwise-fusec.md`。

### aminmax

只把目标 BM16×256 的 warp 数从 4 调为 2，保留 256 个 CTA、3 stages、单次加载和两棵传播 NaN 的 FP32 归约树。另按 AM-OUT-R3 修复 out。 减少 warp 后每线程工作量增加。通用及非连续 out 的临时结果与复制有额外开销，需验证 small_out、步幅和对象身份。

源码 SHA-256 为 `b442114d17e92f81a4b75f9f4c3c9dd7efa59878838a69e44acb8fb2021a4545`。参考 `Utilization.md`、`Optimization/Utilization/reduction.md`、`Optimization/Compute/reduction.md`。

### conv2d

沿用 patch[576,2048] 和原生产核。GEMM 的 K 分块从 32 改为 64，9 次循环覆盖全部 576 项。保持 FP32 累加、一次 bias 加法、NCHW 输出及反向路径。 GEMM 每块静态共享内存由 4096 增至 8192 字节。需检查边界、FP32 累加误差和两核总耗时。

源码 SHA-256 为 `22898d7a8fd2cbaa822d6951ea5f173d6f25d9aa4501d1081a0d789943846984`。参考 `Utilization.md`、`Optimization/Utilization/gemm.md`、`Optimization/Memory/gemm.md`。

### mm

仅将小矩阵路径改为 2 个 warp。32 个 CTA 保持 16×32×64 分块、2 stages、M 与 K 尾部掩码及 mm_out。 两 warp 仍生成 mma.sync。供数并发可能下降，需复核 M=15、K=160 和 out 写入。

源码 SHA-256 为 `af3d4aed5274d278dce106b6a1444c9c1200e7a3b6763e1c9be50a2ba8adf0ec`。参考 `Utilization.md`、`Optimization/Utilization/gemm.md`。

### mv

每行一个 CTA。分别加载两段 512 项并转 FP32，以 tl.fma(a0,b0,a1*b1) 合并对应乘积后求和，写回 FP16。保留 160 个 CTA、4 个 warp 和 1 stage。 求和顺序变化可能影响正负抵消时的相对误差。需用原阈值复核近零结果。

源码 SHA-256 为 `03cc44045c9a580edca3a02b49f8893e7b2478c44fc2907b567da98435d882d9`。参考 `Compute.md`、`Optimization/Memory/gemv.md`、`Optimization/Utilization/reduction.md`。

### softmax

432 个单 warp CTA 以 432 为行步长，前 160 个各处理 3 行，其余 272 个各处理 2 行。保留 FP32 稳定算法、全负无穷处理、half_to_float、out 和反向接口。 CTA 串行处理多行可能增加延迟，需检查最后一行、特殊浮点值与 FP32 输出。

源码 SHA-256 为 `bd3bb740f0f729841058ac110b0c153849818b0a7361b2de2dfc31b9cc2d0b0f`。参考 `Utilization.md`、`Optimization/Utilization/reduction.md`。

### topk

512 个块各读 2048 项，保留 12 位局部索引编码，每块写入 10 个 int64 键。单个 8 warp CTA 以 8192 项掩码归并 5120 个键，按原索引读取 FP16 原值。 每次分配并写满 40960 字节临时区。归并核寄存器从 48 增至 91，可能抵消局部并行收益。需验证跨块并列值、NaN、无穷和唯一索引。

源码 SHA-256 为 `a2b2c7df4f276629450846c75537a0f9a513dff81df254fa10ef2a2b0e25cca9`。参考 `Utilization.md`、`Optimization/Utilization/reduction.md`、`Optimization/Memory/reduction.md`。

## 接口与差异复核

对照 `round2/profile/winners.json` 指向的 `round2/profile/winners/<operator>.py`。所有原函数参数保持一致，七份源码哈希互异且与各自基线不同。对每个基线副本应用 `diffs/<operator>.performance.patch`。仅 aminmax 需要先应用 `diffs/aminmax.compatibility.patch`。已核对八份补丁，回放后的七份文件与完整候选逐字节一致。

AM-OUT-R3 在调整形状前先验证两个输出的 dtype、device 和布局。通用指定维路径用保留归约维的临时输出，仅对临时结果压缩指定维度。全局路径按 keepdim 分配标量或全单例临时输出。两条路径均复制回调用方的原对象。BM16 连续输出直接写入，非连续输出由同一 BM16 核写密集临时结果再复制，保留目标 NaN 传播。正确形状的视图保留原步幅，无 out 的热路径不增加临时结果。整合时保留按已处理维更新归约长度的原逻辑。

Profiler 须按原断言验证 small_out，不能继承基线豁免。另检查 dim=0、-1、None，两种 keepdim，空缓冲区、步幅为 2 的输出及哨兵、对象身份、错误 dtype/device。通用与全局归约核保留基线的数值逻辑。

softmax 的行号按模 432 分组，恰覆盖 0 到 1023。topk 每块保留局部前 10，未入选的元素在本块已有 10 个更大的唯一键。局部索引 0 到 2047 可放入 12 位，块号乘 2048 后加局部索引可还原全局索引。需复核 2047/2048 边界、同块 10 个最大值、并列值、带符号零、NaN、无穷和精确 gather。

## 离线编译证据

使用 Triton 3.8.0 和 ptxas 12.9.86，在不可见 CUDA 设备的进程内提取目标 @triton.jit 定义，按实际启动常量、16 字节对齐假设和 sm_80 生成 cubin。检查未运行 FlagGems 包装层、其他输入分支或 GPU。两侧均无 ptxas spill。mm 与 conv2d GEMM 均保留 FP32 累加的 mma.sync，mv 含 FP32 FMA。下表为编译器静态数据，无法据此判断实际占用率或加速幅度。

| 内核 | warp 数 | 每线程寄存器，基线 → 候选 | 每块共享内存 B，基线 → 候选 | 去除调试信息的 PTX 对比 |
|---|---:|---:|---:|---|
| `_abs_cuda_flat_kernel` | 1 | 18 → 42 | 0 → 0 | 不同 |
| `_aminmax_bm16_kernel` | 2 | 32 → 32 | 32 → 32 | 不同 |
| `_conv2d_im2col_kernel` | 4 | 25 → 25 | 0 → 0 | 相同 |
| `_conv2d_patch_gemm_kernel` | 4 | 40 → 48 | 4096 → 8192 | 不同 |
| `_mm_o0_smalltile_kernel` | 2 | 46 → 48 | 6144 → 6144 | 不同 |
| `_mv_o0_row_kernel` | 4 | 21 → 22 | 16 → 16 | 不同 |
| `_softmax_sm80_row_kernel` | 1 | 50 → 54 | 0 → 0 | 不同 |
| `_topk_sm80_local_kernel` | 4 | 55 → 32 | 16 → 16 | 不同 |
| `_topk_sm80_merge_kernel` | 8 | 48 → 91 | 64 → 64 | 不同 |

`offline_sm80.json` 列出每个目标内核的静态参数、资源与 TTGIR、PTX、cubin 摘要。临时编译记录保存在本机 `isolated/asm/`，Profiler 需另采集实际启动和运行时数据。

## profiler_input

在共享仓库根目录使用 Python 3.10.12、PyTorch 2.14.1+cu126、Triton 3.8.0 和 FlagGems 5.5.0。完整 .py 由原 benchmark 通过 importlib 加载，首次调用时 JIT，无额外扩展。可按以下命令检查语法。

```bash
python3 -B -c 'from pathlib import Path; [compile(p.read_bytes(),str(p),"exec") for p in Path("Experiment/PASI-597/round3/orch1/candidates").glob("*.py")]'
```

正式流程由 Profiler 的 `round3/profile/evaluate.py` 读取原子发布的清单。每项的 `profiler_command` 提供独立复现命令，仅在持有本轮测量锁且 GPU0 独占时串行运行。复测须换新的输出目录。`round3/profile/runner.py` 与 Analyze 模板指定的第二轮 runner 逐字节一致，smoke 脚本也一致。

冻结数据和原断言沿用 `Experiment/PASI-597/baseline/{source,data}` 与 `Operator/{intro/<operator>.md,benchmark/<operator>_benchmark.py}`。GPU0 A100 80GB PCIe，CPU 0–7，OMP/MKL 各 8 线程，seed 20270102，smoke seed 20270103。原预热 5 次再加 20 次，图预热回放 5 次，100 次调用一图，3 组各 50 个样本。记录 graph median、P95、CV、分组中位数、eager 及端到端时间。原始参考 ID 为 `r0_baseline_<operator>`，直接对照使用上表各自胜者。

发布标志与计划已在实现前核验，生成清单前再次核验。

- `round3/analyze/plans.json` SHA-256 `a16590ee10b1c3aad4ce60c1fe5f990191724a558310b7a3ea0751337fa66449`
- `round3/analyze/report.md` SHA-256 `7b8b02a70cf4280dac45f785756b2e26474e53bf443f3d40122e47e4fdbaa6e0`
