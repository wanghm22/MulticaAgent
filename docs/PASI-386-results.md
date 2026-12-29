# PASI-386：七算子三轮优化结果

完成三轮优化，交付七份可独立替换 `Operator/code/<operator>.py` 的完整源码；`_flash_attention_forward.py` 保持原始哈希。
三轮共生成42个独立优化候选。第1轮另有12份正确性修复副本，不计为额外优化轮次。累计覆盖61个唯一版本，48个通过，13个未进入可复用案例库。

实测环境：NVIDIA A100 80GB PCIe（SM80，108 SM），driver 575.57.08，Python 3.10.12，PyTorch 2.14.1+cu126，Triton 3.8.0，FlagGems 5.5.0；Profiler 独占 GPU0，8个CPU线程。

## 同期性能结果

下表为原始与最终源码在同一时段、同一GPU上的官方有限值目标用例完整调用均值（µs）。加速比为原始均值/最终均值，包含分配与全部 kernel 启动。

| 算子 | 官方目标用例 | 原始 µs | 最终 µs | 加速 | 最终来源 |
|---|---|---:|---:|---:|---|
| abs | fp32 [1024,1024] | 47.63 | 14.47 | 3.29× | 第1轮 / orch0 |
| aminmax | fp16 [4096,256], dim=1 | 35.07 | 20.33 | 1.73× | 第2轮 / orch0 |
| conv2d | fp16 x[2,64,32,32], w[64,64,3,3], bias; stride/pad/dilation=1 | 47.35 | 26.74 | 1.77× | 第3轮 / orch2 |
| mm | fp16 [15,160] × [160,1024] | 39.20 | 16.48 | 2.38× | 第3轮 / orch1 |
| mv | fp16 [160,1024] × [1024] | 34.69 | 17.43 | 1.99× | 第2轮 / orch1 |
| softmax | fp16 [1024,1024], dim=-1 | 31.26 | 16.09 | 1.94× | 第2轮 / orch0 |
| topk | fp16 [1048576], k=10, largest/sorted | 99.70 | 31.62 | 3.15× | 第2轮 / orch2 |

每项4个1秒同步窗口，seed=0/1/2/0，AB/BA交替，warmup=5；诊断另有每轮100批×20调用，host/eager CUDA event/CUDA Graph分别记录。只在隔离副本中把等待30秒改0、窗口60秒改1秒，官方输入、CPU reference、断言与容差保持不变。
采样范围为本机上述目标shape，未锁频、无cache flush。原始 abs/aminmax/mm/softmax 仅作有限值性能参考；最终源码另通过已列出的API回归。原始参考未重新进入候选选择或可复用案例库。
轮内提升要求三次换序完整调用比值及 eager-event 比值均超出 max(3%, 2×run-median CV)。第三轮仅 mm/conv2d 晋升，其余保留上轮版本；第二轮 mv 的小幅收益保留中等置信度记录。

## 每轮胜者与源码来源

| 算子 | 第1轮 | 第2轮 | 第3轮最终 |
|---|---|---|---|
| abs | `fix_r1_o0_abs_v1` | `fix_r1_o0_abs_v1` | `fix_r1_o0_abs_v1` |
| aminmax | `fix_r1_o0_aminmax_v1` | `r2_o0_aminmax_v1` | `r2_o0_aminmax_v1` |
| conv2d | `r1_o2_conv2d_v2` | `r1_o2_conv2d_v2` | `r3_o2_conv2d_v2` |
| mm | `fix_r1_o1_mm_v1` | `fix_r1_o1_mm_v1` | `r3_o1_mm_v2` |
| mv | `r1_o1_mv_v2` | `r2_o1_mv_v2` | `r2_o1_mv_v2` |
| softmax | `fix_r1_o0_softmax_v2` | `r2_o0_softmax_v1` | `r2_o0_softmax_v1` |
| topk | `r1_o2_topk_v1` | `r2_o2_topk_v2` | `r2_o2_topk_v2` |

完整源码、真实代码父版本、比较基线、创建轮次、测量轮次及SHA-256均保留在选择清单、知识卡和SQLite中。

## 最终实现

- **abs**：目标连续张量使用扁平普通 Triton JIT；保留 complex→real GPU 回退及 abs_ 行为。
- **aminmax**：目标行归约使用 NaN-safe 普通 JIT 入口，减少包装开销，保留 dim/keepdim/out 路径。
- **conv2d**：继承 FP32 dot(accum) 卷积核；无梯度且元数据严格匹配时直接启动，含梯度及其它属性走原 Conv2d.apply。
- **mm**：目标小 M 矩阵使用单次 SIMT 完整点积，480 CTA、FP32 乘法与归约；保留通用路径、mm_out 与零 K 修复。
- **mv**：目标连续输入使用每 CTA 一行的 FP32 归约及固定步长，保留其它 stride/shape 回退。
- **softmax**：目标公开入口直接启动稳定 FP32 max/exp/sum 归约；保留连续内部输出、非连续 out 写回与 backward。
- **topk**：两阶段精确 uint64 数值/索引键选择与原值 gather；保留 NaN、±0、索引破同值及通用/梯度回退。

## 正确性与计量边界

最终7/7源码与Profiler实测选中版本逐字节一致。候选官方检查至少使用seed 0/1/2；覆盖 complex abs、aminmax NaN、mm零K/相消/非连续out、softmax转置/非连续out、dtype/stride/offset/新鲜输出、非默认流依赖、TopK全部65536种fp16位模式与索引/gather，以及卷积7种部分梯度组合和属性回退。基线的部分常规API证据按同hash/环境引用，新增回归重新执行。具体覆盖与复用边界见原始报告。
第1轮修复了原始代码继承的复数abs、NaN传播、零K及softmax输出布局问题；第2轮卷积展开候选因非constexpr编译失败被排除。失败源码、原卡和日志保留在独立审计中。
Nsight Compute 实际返回 ERR_NVGPUCTRPERM（RmProfilingAdminOnly=1）。cycles、IPC、cache miss、DRAM及执行管线计数器保持null；CUPTI启动维度/寄存器/shared-memory信息单独保存。硬件瓶颈分类保持 insufficient_data，不把逻辑带宽或估算occupancy当成实测利用率。CPU、多GPU及完整ATen契约没有做穷尽验证。

## 记忆与交付

SQLite完整性检查通过、外键无错误。三轮各7条选择均已保存，历史观测追加保留；未验证及正确性失败版本不供经验复用。

| 表/视图 | 行数 |
|---|---:|
| `cases` | 48 |
| `reusable_cases` | 48 |
| `measurement_history` | 684 |
| `official_run_history` | 301 |
| `round_selections` | 21 |
| `steps` | 33 |

- `PASI-386-final-operators.zip`：七份最终源码、完整SHA-256清单和本报告。
- `PASI-386-evidence.tar.gz`：原始快照、三轮候选/结果/原始样本/命令/追踪、知识卡、审计、SQLite及三个数据库检查点。省略JIT编译缓存与重复嵌套包。
- 所有附件通过PASI-386任务评论交付；PR保留七份生产源码与本报告。
- 同环境下可运行 `python3 Operator/benchmark/<operator>_benchmark.py` 复查官方目标用例。归档中的Profiler工具提供缩短窗口的复测流程；异地重放需映射原工作区路径并重建省略的JIT缓存。日志中的原始命令与源hash是核对依据。
