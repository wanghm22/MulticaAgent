status: **ok**

iteration: **2/3**; orchestrator: **2**. 七份候选实现交付完成；GPU 编译、正确性和性能均未执行，不能视为已验证通过或已加速。

共享仓库根：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。所有产物仅供本流水线 Conductor/Profiler 读取，未上传附件；未提交、推送或创建 PR。

## base_candidate_id 与使用的示例

七份代码分别从 `round1/profile/winners.json` 的 `selected_source` 起步，原哈希在开始与结束均匹配。当前胜者完整文件及 `Operator/intro/<op>.md`、冻结 `baseline/source/Operator/benchmark/<op>_benchmark.py` 为具体接口/实现示例；原 benchmark 与冻结副本七组均逐字节一致，见 `reference_sha256.json`。

计划来自 `round2/analyze/plans.json` 与 `report.md`；精确来源哈希和七项分工见 `analyze_inputs.json`。Memory/Utilization/Compute 及所列 Optimization 文档仅用于通用原则，不迁移 K3 专属代码。本机 x86_64、双 A100 80GB PCIe，目标 GPU0/SM80；Python3.10、torch2.14.1+cu126、Triton3.8.0。未读取 kope、SQLite、知识卡片、历史 Iteration 实现或进行记忆记录。

## candidates[]

| operator | candidate_id | plan_id | base_candidate_id | 完整代码 | 固定配置 |
|---|---|---|---|---|---|
| abs | `r2_o2_abs` | `P597-R2-ABS-O2-STORECS` | `r1_o0_abs` | `candidates/abs.py` | BLOCK1024/grid1024/4warps/1stage; load.ca/store.cs |
| aminmax | `r2_o2_aminmax` | `P597-R2-AMINMAX-O2-HALFCOMPARE` | `r1_o1_aminmax` | `candidates/aminmax.py` | BM16/BN256/grid256/4warps/3stages; fp16 exact compare |
| conv2d | `r2_o2_conv2d` | `P597-R2-CONV2D-O2-CO16` | `r1_o1_conv2d` | `candidates/conv2d.py` | patch2048x576; GEMM32x16x32/grid64x4/4warps/2stages |
| mm | `r2_o2_mm` | `P597-R2-MM-O2-UNROLL5` | `r1_o0_mm` | `candidates/mm.py` | 16x32x32/grid32/4warps/2stages; static_range五步 |
| mv | `r2_o2_mv` | `P597-R2-MV-O2-VECRETAIN` | `r1_o0_mv` | `candidates/mv.py` | BLOCK1024/grid160/4warps/1stage; vec.ca/evict_last |
| softmax | `r2_o2_softmax` | `P597-R2-SOFTMAX-O2-ROWS2` | `r1_o0_softmax` | `candidates/softmax.py` | 2x1024/grid512/4warps/1stage |
| topk | `r2_o2_topk` | `P597-R2-TOPK-O2-HEADMERGE` | `r1_o0_topk` | `candidates/topk.py` | local unchanged; scratch256x10; merge256 lanes/1CTA/8warps/1stage |

每项 source 为 manifest 中的准确完整路径，sha256 覆盖完整文件；`patches/<operator>.patch` 可应用于对应完整 winner 文件（文件名 `<operator>.py`，`patch -p1 < <operator>.patch`）。公开签名与别名保持当前 winner，不从原始 Operator/code 重建。

## 改动、构建与风险

- **r2_o2_abs**：Only CUDA target tl.store cache_modifier changed from .wb to .cs; load .ca, arithmetic, all masks, grid 1024, BLOCK 1024, 4 warps, 1 stage and dispatch are unchanged. Both abs and abs_ use the same modified kernel.
  风险：SM80 lowering/PTX store modifier has not been checked; Profiler must reject or mark equivalent if unsupported/unchanged. .cs can harm hot-address output reuse, particularly consecutive abs_ calls; speedup is unmeasured.
- **r2_o2_aminmax**：Only exact fp16 SM80 _aminmax_bm16_kernel comparisons now retain loaded fp16 values with explicitly typed fp16 +/-infinity identities instead of widening to fp32. NaN-propagating ALL minimum/maximum combiners, both reductions, FP16 output and BM16/BN256/grid256/4warps/3stages remain unchanged.
  compatibility_diff: AM-OUT-R2: an early out handler derives keepdim/final shapes from original input shape and canonical reduction dimensions, validates a two-tensor tuple with matching dtype/device/strided layout, reduces through the unchanged no-out path into dense temporaries, and copy_ writes the final-rank user buffers. Correctly shaped strided views retain strides, data_ptr and object identity; no original dim squeeze is applied to user buffers. Empty/mismatched outputs resize to expected final shape, with a deprecation warning for resizing nonempty outputs. Global dim=None and exact-target out use the same dense-then-copy policy.
  风险：Triton may still internally promote fp16 minimum/maximum; compiler resources and PTX equivalence remain unmeasured. NaN, signed zero, fp16 subnormals/adjacent values and inf behavior need Profiler GPU validation with unchanged thresholds. All out variants now allocate dense results and copy_; that compatibility overhead is included in the call and is not part of the out=None target performance change. small_out, target/global/strided out, resize behavior, identity and sentinel preservation are mandatory Profiler checks; no known-smoke-failures exemption is allowed for this candidate.
- **r2_o2_conv2d**：Only patch GEMM output channel tile changes 32 to 16: co index, fp32 accumulator [32,16], implied B [32,16] and transposed output [16,32]; grid changes (64,2) to (64,4). Producer and all 18 BK32 fp32 dots are unchanged.
  风险：CTA128→256会让patch沿co块重复读取次数2→4，并增加调度成本，可能比winner更慢。 这是已有patch GEMM的co分块实验，不是上轮已慢的原implicit-conv M32/NCHW重写。 No Triton JIT or GPU execution: SM80 compilation of the [32,16] dot tile, numerical results and resource usage remain unverified. Correctness, target thresholds, fallback smoke and GPU performance are delegated to Profiler; no speedup is claimed.
- **r2_o2_mm**：Only the target smalltile K loop changes range(0,K,BK) to tl.static_range(0,K,BK), retaining the same single fp32 accumulator and ordered five BK32 dot updates.
  风险：展开可能增加代码体积和寄存器，或失去原流水；编译器也可能已自动完成同一变换。 Triton JIT/IR/PTX was not generated; codegen distinction versus the incumbent remains unverified. Compiler may already unroll the original loop, in which case Profiler must mark equivalent and report no optimization gain. Correctness, target thresholds, fallback smoke and GPU performance are delegated to Profiler; no speedup is claimed.
- **r2_o2_mv**：Only the target row kernel vector tl.load adds cache_modifier=.ca and eviction_policy=evict_last; matrix load, arithmetic, metadata guards and launch remain byte-for-byte unchanged.
  风险：vec只有2KB，可能本来就始终命中；hint只是建议，不保证缓存驻留或实际内存流量降低。 同warp数/同CTA布局保证仅比较vec缓存策略，不能把无硬件计数器的逻辑复用称为实测命中率。 Triton JIT/PTX was not generated; support for the exact .ca/evict_last combination and actual vec eviction hint distinction remain unverified. No substitute cache policy has been used. Correctness, target thresholds, fallback smoke and GPU performance are delegated to Profiler; no speedup is claimed.
- **r2_o2_softmax**：Added exact-target _softmax_sm80_rows2_kernel with a [2,1024] tile and independent axis=1 fp32 stable reductions. Changed guarded target launch from 1024 one-row CTAs to 512 two-row CTAs; retained 4 warps / 1 stage and all output dtype, half_to_float, dispatch/fallback/backward logic.
  风险：Two-row 2D layout may increase register pressure or lane communication; fewer CTAs does not establish speedup. CUDA JIT, output/half_to_float, adjacent rows with very different values and special-value correctness are not run and require Profiler validation.
- **r2_o2_topk**：Replaced only merge selection with 256 per-list register heads and int32 list ranks; each iteration reduces full unique int64 keys and advances only the winning list. Merge launch BLOCK changed 4096->256; local code/key, local BLOCK4096/grid256, scratch[256,10], 8 merge warps / 1 stage and guard/autograd/fallback remain unchanged.
  风险：Stride-10 initial heads and one dependent masked scratch load per output may offset smaller reductions. CUDA JIT and exact topk validation are not run. Profiler must cover ten winners from one list, cross-list ties, all-zero/-inf, NaN/inf, signed zero, valid unique indices and precise gathers.

构建无需独立 C++/CUDA 扩展。仅 Python 语法检查命令：

```sh
/usr/bin/python3 -m py_compile /home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/*.py
```

实际 GPU 构建由 Profiler 在 SM80 通过 importlib 加载后首次合法调用触发 Triton JIT；逐算子完整 argv/环境见 `profiler_input.json` 的 commands 和 `profiler_commands.sh`。本轮已运行 `audit.py`：7/7 Python 语法通过、公开签名相同、可执行 AST 存在变化、incumbent 哈希不变。另已审查 fallback、Conv2d/softmax backward 及 topk guard/local kernel。完整记录见 `static_checks.json` 和各 `workers/*/` 的检查日志。未进行 CUDA JIT/PTX/IR 生成、正确性检查或性能测量；abs/mv 提示、mm 展开及 aminmax 比较 lowering 是否 equivalent 待 Profiler 判断。

## failed_workers[]

`[]`。三个隔离 worker（elementwise、linear、selection）均已在本次前台运行内返回；七份代码全部实改，无失败或替代方案。元数据为 `workers/<group>/result.json`。

## profiler_input

- 完成标志：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/manifest.json`；对象含 iteration=2、orchestrator=2 与七项 candidates，最后原子写入。
- 自包含完整代码、准确 source/hash、统一参数和逐项可执行命令：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/profiler_input.json`。
- 比较基线：`/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/winners.json`，逐项 base_candidate_id 如上；禁止修改 incumbent。
- 参数：冻结 baseline/data，seed20270102、smoke seed20270103；原预热5+额外20；graph100 calls/replay、warmup replay5、3blocks×50samples=150；主指标 GPU graph median µs/call，另记 P95/CV/block median/eager/e2e。GPU0独占并串行执行；CPU affinity0–7、8线程。完整调用全部 kernel、临时缓冲和 copy_ 都计入；原精度和断言不变。
- 所有新候选命令均不传 known-smoke-failures；aminmax 原 small_out 必须通过，另测 target/global/dim/keepdim、空与 strided out、对象/data_ptr/stride/哨兵保留，兼容性开销单列。仅未修改 incumbent 可披露既有缺陷。
- topk 保留精确多重集合、排序、索引唯一且合法、原值 gather；加十个最大值同一局部列表、跨块 ties、全零/全负无穷/NaN/inf/signed-zero。softmax 验证相邻两行差异、特殊值、half_to_float/out/backward。全部逐项额外检查见 profiler_input.validation_contract 与 candidates[].additional_profiler_validation。
- 两次独立比较均超出 max(2%,2×比较CV,独立median漂移) 才提升；噪声内或失败保留 winner，不在此任务进行正式排名。
