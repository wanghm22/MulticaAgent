status: **insufficient_data**；七项均为此状态，confidence 均为 **low**，不阻塞第二轮。下列 `primary_bottleneck` **仅为待验证主假设**，已确认分类均为空；不能把胜者改善的高置信度当成瓶颈置信度。

共享根目录为 `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent`。下文 `P=Experiment/PASI-597/round1/profile`，`W=P/winners`，`B=Experiment/PASI-597/baseline`；均为 Agent 内部读取引用，不是用户附件。

依据 `Judgement.md:3-17`：Compute 需结合计算单元/指令证据；Memory 需缓存、带宽、load/store stall；Utilization 需 IPC、依赖/调度与负载证据。已读对应三份分类文档，未将 CPU/RVV 建议套用于 GPU。

`P/report.md`、`P/results.json`、`P/winners.json` 与目标编译元数据相互核验：七份 winner 的副本、受测源码及复测 SHA 一致；逐算子的输入 hash、benchmark、GPU、精度开关及数值采样参数一致。复测 `protocol.validity/confidence` 沿用旧说明文字；首测 smoke 与复测原目标断言均通过，不宣称复测重跑 smoke。报告第180行“需收集元数据”为陈旧说明，结构化记录已 collected 且 SHA 匹配。

实测为 GPU0 A100 80GB PCIe、108 SM、40 MiB L2，非双卡合计；固定热输入、不清缓存，graph 每样本100次调用，首测/独立复测各150样本，预热5+20，CPU 0–7/8线程。下表两次 median 相同，单位 µs/call。

|算子 / candidate_id|median|primary_bottleneck（假设）|当前源码与入口|
|---|---:|---|---|
|abs / r1_o0_abs|3.38944|Memory|`W/abs.py:36,58`|
|aminmax / r1_o1_aminmax|2.50880|Utilization|`W/aminmax.py:189,304`|
|conv2d / r1_o1_conv2d|18.56512|Utilization|`W/conv2d.py:354,371,507`|
|mm / r1_o0_mm|3.08224|Utilization|`W/mm.py:578,624`|
|mv / r1_o0_mv|2.08896|Utilization|`W/mv.py:73,102`|
|softmax / r1_o0_softmax|3.64544|Memory|`W/softmax.py:448,524`|
|topk / r1_o0_topk|27.06432|Utilization|`W/topk.py:28,58,139,148`|

各项 `evidence_for / evidence_against`：

- **abs**：0.125 abs-op/B、2474.92逻辑GB/s 提示验证数据供给；反证是8MiB工作集可容于L2，未证实任何带宽饱和或访存stall。
- **aminmax**：256 CTA/108 SM=2.37，延迟较同轮incumbent下降11.55%，短归约值得核查；但256 CTA可覆盖全部SM，842.45逻辑GB/s也不能排除Memory。
- **conv2d**：两kernel，GEMM仅128 CTA、18个K tile，端到端8.13 TFLOP/s；但无阶段时间。2,359,296 B patch至少写读4,718,592 B，未计入598,144逻辑B，252.44 FLOP/B不能代表实际DRAM强度。
- **mm**：32 CTA单kernel最多同时覆盖32/108=29.63% SM，时延下降32.96%；但覆盖上界不是实测利用率，1.59 TFLOP/s不足以排除启动、计算或访存限制。
- **mv**：160 CTA/108 SM=1.48，2.09µs提示验证短调用调度/归约；但CTA数已足够覆盖全部SM，0.993 FLOP/B仍允许访存限制。
- **softmax**：4MiB逻辑I/O、1150.56逻辑GB/s提示验证缓存供给；但无饱和证据，exp/归约也可能主导。脚本work/B=1不是可靠IEEE FLOP/B。
- **topk**：256 CTA后接1 CTA合并，各10次依赖选择，提示串行尾部；但缺阶段占比，96/48寄存器且均0 spills，不能宣称溢出。77.49逻辑GB/s漏计scratch，工作量未知。

`missing_metrics`：`B/logs/ncu.csv` 为 ERR_NVGPUCTRPERM，`ncu-permission.txt` 为 RmProfilingAdminOnly=1；本轮未重试。最少需同目标逐kernel时间、cycles/instructions/IPC及相关计算管线活跃度，L2/DRAM实际流量/峰值比例与cache miss，以及访存/依赖/同步stall、SM活跃负载。conv2d/topk须分阶段；softmax须区分SFU；mm须查小网格覆盖。匹配时钟/精度的峰值分母缺失，峰值计算/带宽利用率、IPC、stall比例均为空。静态寄存器与零spills不是动态利用率。补测仅为以后建议，不等待授权或重跑。

`analyze_input`：以上主假设、证据和W中源码逐项对应；先读当前胜者，勿从 `Operator/code` 重启。保持冻结输入和原精度，不按输入值特化；所有已有回退、out/in-place和smoke契约继续有效。原目标约束：abs绝对/相对误差<1e-5/1e-4；aminmax两端绝对误差<1e-2且min≤max；conv2d逐元素误差≤0.01+0.01×|ref|；mm绝对/相对均<1e-2；mv为<1/<1e-2；softmax绝对误差及行和误差<1e-2且有限输入输出非负；topk保持精确值多重集合、gather、唯一合法索引、排序及NaN/inf等边界。aminmax的 `small_out` 仍有既有Dimension out of range，未宣称完整API通过。

逐算子shape/dtype、正确性实测值、精确源码SHA、原始来源、测量JSON指针、命令/日志和补测重点见同目录 `judgements.json`。未优化或修改算子，未读写经验库，后续由Conductor接续。
