status: **ok**

iteration: **3**；全部 manifest 候选、7 个 incumbent 及 7 个同轮 r0 原始 reference 已测试，未测试 0；准确数目见 coverage。

benchmark_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/benchmark`。复用 baseline 冻结输入、精度断言、CUDA graph 事件主指标；不修改原候选或 `Operator/code`。

## environment

GPU0 NVIDIA A100 80GB PCIe / SM80 / 108 SM / 40 MiB L2；UUID GPU-833ea238-61de-fb95-99d0-ac9630763afd。driver 575.57.08；Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。CPU affinity 0–7，OMP/MKL/torch 8、interop 1。未更改或锁定时钟/功耗，空闲降频可能发生；实际快照在 logs/gpu-environment.csv。逐次版本、精度开关、输入 hash、命令保存在 results.json 和 runs/<candidate>/。

## 测量与正确性

主指标 graph median µs/call，越低越好。原预热 5 + 额外 20；每 graph 捕获 100 次调用，预热 replay 5 次；3 block × 50 = 150 个样本，每个样本为 100 次调用平均值。另有 eager event / 同步端到端各 150 样本。std 为 ddof=1，P95 线性插值。固定热数据，无 cache flush。graph 与 eager 输出逐位相同。候选逐个进程运行，每次启动前检查 GPU0 无其它计算进程。

额外随机种子 20270103，所有候选与 incumbent 使用相同 smoke：不同形状/dtype、dim、keepdim、out/in-place；topk 检查索引唯一、范围、精确 gather、精确值多重集合、排序，并覆盖全零/重复值/全负值/仅十个不同正数其余零/NaN-inf/全负无穷及小形状。完整逐用例状态与错误堆栈保存在 JSON/日志。

既有缺陷按本轮 incumbent 真实 smoke 重新确认：r1_o1_aminmax 的 small_out 报 Dimension out of range。仅 incumbent 标记此遗留限制；本轮新 aminmax 必须通过 small_out，否则排除。第 1 轮已修复的问题不得继续豁免。原目标断言与全部 smoke 集合及数值容差保持不变。

领先者、噪声内并列者、aminmax 接口修复者与 incumbent 另行独立复测 150 样本。新候选在两次采样中均须超出 max(2%, 2×所有比较 CV, 独立 median 漂移) 才因性能替换 incumbent；若接口修复者两次均在相同噪声内且无新增回归，按预先约定优先修复者，不宣称提速。重复数据独立保存，不静默合并。

## winner_candidate_id

| operator | winner | median µs | repeat µs | 相对 incumbent 观测速率变化 % | 相对次优观测速率变化 % | confidence |
|---|---|---:|---:|---:|---:|---|
| abs | `r1_o0_abs` | 3.39968 | 3.38944 | 0.00000 | -1.20482 | low comparative confidence; incumbent retained |
| aminmax | `r3_o2_aminmax` | 2.50880 | 2.50880 | 0.40817 | 0.40817 | high for observed interface repair; low for any performance difference; low confidence versus tied new candidates |
| conv2d | `r3_o1_conv2d` | 11.03872 | 11.04896 | 24.11874 | 24.11874 | high for improvement over incumbent on frozen hot graph workload |
| mm | `r2_o1_mm` | 2.66240 | 2.66240 | 0.00000 | -1.15384 | low comparative confidence; incumbent retained |
| mv | `r1_o0_mv` | 2.09920 | 2.09920 | 0.00000 | -0.48781 | low comparative confidence; incumbent retained |
| softmax | `r2_o0_softmax` | 3.28704 | 3.26656 | 0.00000 | 0.31153 | incumbent retained; no new candidate proven faster |
| topk | `r3_o0_topk` | 17.00864 | 17.00864 | 8.60927 | 8.60927 | high for improvement over incumbent on frozen hot graph workload |

abs: Within conservative noise bound in at least one scan; retain incumbent. Ties: ['r3_o1_abs', 'r3_o2_abs', 'r3_o0_abs']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r3_o1_abs", "incumbent_candidate_id": "r1_o0_abs", "first_latency_reduction_fraction": 0.01204819699576587, "repeat_latency_reduction_fraction": 0.009063425513931023, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0030120711644766596, "first_fastest_block_medians_us": [3.3587199449539185, 3.3587199449539185, 3.3587199449539185], "first_incumbent_block_medians_us": [3.399679958820343, 3.399679958820343, 3.399679958820343]}`

aminmax: Verified incumbent interface defect repaired with no new regression; both scans fall in the same noise interval. Selected by predeclared compatibility tie rule; speedup is not established. Selected the lowest measured median as representative of the reported tie group; unique superiority is not established. Ties: ['r1_o1_aminmax', 'r3_o0_aminmax']. Interface repairs: ['small_out']; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r3_o2_aminmax", "incumbent_candidate_id": "r1_o1_aminmax", "first_latency_reduction_fraction": 0.004065071429788292, "repeat_latency_reduction_fraction": 0.004065071429788292, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.5088000297546387, 2.519040107727051, 2.519040107727051], "first_incumbent_block_medians_us": [2.5088000297546387, 2.519040107727051, 2.519040107727051], "compatibility_repair_comparisons": [{"candidate_id": "r3_o2_aminmax", "first_relative_latency_change": -0.004065071429788292, "repeat_relative_latency_change": -0.004065071429788292, "noise_bound_fraction": 0.02, "within_noise_both": true}, {"candidate_id": "r3_o0_aminmax", "first_relative_latency_change": 0.0040649531215395385, "repeat_relative_latency_change": 0.0, "noise_bound_fraction": 0.02, "within_noise_both": true}, {"candidate_id": "r3_o1_aminmax", "first_relative_latency_change": 0.16260155580079538, "repeat_relative_latency_change": 0.16260155580079538, "noise_bound_fraction": 0.02, "within_noise_both": false}], "compatibility_preference": true, "repaired_cases": ["small_out"], "repair_noise_bound_fraction": 0.02}`

conv2d: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r3_o1_conv2d", "incumbent_candidate_id": "r2_o0_conv2d", "first_latency_reduction_fraction": 0.19431988913223774, "repeat_latency_reduction_fraction": 0.19176035919750345, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0009276508974294106, "incumbent_median_drift_fraction": 0.002242082626691677, "first_fastest_block_medians_us": [11.038719415664673, 11.038719415664673, 11.038719415664673], "first_incumbent_block_medians_us": [13.690880537033081, 13.701119422912598, 13.701119422912598]}`

mm: Within conservative noise bound in at least one scan; retain incumbent. Ties: ['r3_o2_mm', 'r3_o0_mm', 'r3_o1_mm']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r3_o2_mm", "incumbent_candidate_id": "r2_o1_mm", "first_latency_reduction_fraction": 0.01153843742877958, "repeat_latency_reduction_fraction": 0.01153843742877958, "noise_bound_fraction": 0.021161478283046094, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.6316800713539124, 2.6316800713539124, 2.6316800713539124], "first_incumbent_block_medians_us": [2.662400007247925, 2.662400007247925, 2.662400007247925]}`

mv: Within conservative noise bound in at least one scan; retain incumbent. Ties: ['r3_o1_mv', 'r3_o0_mv', 'r3_o2_mv']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r3_o1_mv", "incumbent_candidate_id": "r1_o0_mv", "first_latency_reduction_fraction": 0.004878085831169554, "repeat_latency_reduction_fraction": 0.00975610067738808, "noise_bound_fraction": 0.026050109604036014, "fastest_median_drift_fraction": 0.004901926866210049, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.088959962129593, 2.088959962129593, 2.088959962129593], "first_incumbent_block_medians_us": [2.099200040102005, 2.099200040102005, 2.088959962129593]}`

softmax: Incumbent has the lowest eligible primary median. Ties: ['r3_o2_softmax']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{}`

topk: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r3_o0_topk", "incumbent_candidate_id": "r2_o0_topk", "first_latency_reduction_fraction": 0.07926831550513991, "repeat_latency_reduction_fraction": 0.07722222948021462, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0022173117843667933, "first_fastest_block_medians_us": [17.008639574050903, 17.008639574050903, 17.008639574050903], "first_incumbent_block_medians_us": [18.472959995269775, 18.472959995269775, 18.462719917297363]}`

## 每候选统计、构建和正确性

| candidate_id | build | target / smoke / regression | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r0_baseline_abs` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.63515 | 3.63520 | 3.61472 | 3.65568 | 0.01570 | 0.43180 |
| `r0_baseline_aminmax` | passed_warmup_and_launch | passed / failed / passed | 150 | 2.85156 | 2.84672 | 2.83648 | 2.85696 | 0.01969 | 0.69045 |
| `r0_baseline_conv2d` | passed_warmup_and_launch | passed / passed / passed | 150 | 25.40376 | 25.37472 | 25.35424 | 25.49299 | 0.05327 | 0.20968 |
| `r0_baseline_mm` | passed_warmup_and_launch | passed / passed / passed | 150 | 4.60068 | 4.59776 | 4.58752 | 4.60800 | 0.02653 | 0.57662 |
| `r0_baseline_mv` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.27196 | 2.27328 | 2.26304 | 2.27328 | 0.02598 | 1.14350 |
| `r0_baseline_softmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 9.72741 | 9.71776 | 9.69728 | 9.75872 | 0.03494 | 0.35918 |
| `r0_baseline_topk` | passed_warmup_and_launch | passed / passed / passed | 150 | 84.80578 | 84.80768 | 84.74624 | 84.85888 | 0.03227 | 0.03805 |
| `r1_o0_abs` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.39983 | 3.39968 | 3.36896 | 3.42016 | 0.02273 | 0.66859 |
| `r1_o0_mv` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.09724 | 2.09920 | 2.08896 | 2.09920 | 0.02605 | 1.24207 |
| `r1_o1_aminmax` | passed_warmup_and_launch | passed / failed / passed | 150 | 2.51679 | 2.51904 | 2.49856 | 2.51904 | 0.02278 | 0.90508 |
| `r2_o0_conv2d` | passed_warmup_and_launch | passed / passed / passed | 150 | 13.69539 | 13.70112 | 13.62944 | 13.71699 | 0.01792 | 0.13083 |
| `r2_o0_softmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.28719 | 3.28704 | 3.27680 | 3.29728 | 0.02590 | 0.78785 |
| `r2_o0_topk` | passed_warmup_and_launch | passed / passed / passed | 150 | 18.46981 | 18.47296 | 18.42176 | 18.48883 | 0.02137 | 0.11570 |
| `r2_o1_mm` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.66200 | 2.66240 | 2.65216 | 2.67264 | 0.02817 | 1.05807 |
| `r3_o0_abs` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.41537 | 3.40992 | 3.39968 | 3.42016 | 0.00973 | 0.28491 |
| `r3_o0_aminmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.52793 | 2.52928 | 2.51904 | 2.53491 | 0.02009 | 0.79457 |
| `r3_o0_conv2d` | passed_warmup_and_launch | passed / passed / passed | 150 | 13.92728 | 13.92640 | 13.90592 | 13.94688 | 0.01564 | 0.11228 |
| `r3_o0_mm` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.65361 | 2.65216 | 2.64192 | 2.66240 | 0.02602 | 0.98071 |
| `r3_o0_mv` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.11195 | 2.10944 | 2.09920 | 2.11968 | 0.02579 | 1.22121 |
| `r3_o0_softmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.63955 | 3.63520 | 3.62496 | 3.64544 | 0.03492 | 0.95953 |
| `r3_o0_topk` | passed_warmup_and_launch | passed / passed / passed | 150 | 17.01547 | 17.00864 | 16.99840 | 17.02912 | 0.01810 | 0.10635 |
| `r3_o1_abs` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.35808 | 3.35872 | 3.33824 | 3.36896 | 0.01157 | 0.34448 |
| `r3_o1_aminmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.92628 | 2.92864 | 2.91840 | 2.92864 | 0.02091 | 0.71457 |
| `r3_o1_conv2d` | passed_warmup_and_launch | passed / passed / passed | 150 | 11.04298 | 11.03872 | 11.00800 | 11.05920 | 0.02065 | 0.18696 |
| `r3_o1_mm` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.69951 | 2.69312 | 2.68288 | 2.70899 | 0.02708 | 1.00328 |
| `r3_o1_mv` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.08745 | 2.08896 | 2.07872 | 2.08896 | 0.02485 | 1.19063 |
| `r3_o1_softmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 5.08054 | 5.07904 | 5.05856 | 5.08928 | 0.02746 | 0.54042 |
| `r3_o1_topk` | passed_warmup_and_launch | passed / passed / passed | 150 | 21.09632 | 21.09440 | 21.07392 | 21.11488 | 0.01805 | 0.08554 |
| `r3_o2_abs` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.36416 | 3.35872 | 3.33824 | 3.38944 | 0.01693 | 0.50317 |
| `r3_o2_aminmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.51561 | 2.50880 | 2.49856 | 2.51904 | 0.01952 | 0.77591 |
| `r3_o2_conv2d` | passed_warmup_and_launch | passed / passed / passed | 150 | 13.77084 | 13.77280 | 13.74208 | 13.78304 | 0.01762 | 0.12794 |
| `r3_o2_mm` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.63475 | 2.63168 | 2.62144 | 2.64192 | 0.02645 | 1.00373 |
| `r3_o2_mv` | passed_warmup_and_launch | passed / passed / passed | 150 | 2.11069 | 2.10944 | 2.09920 | 2.10944 | 0.02807 | 1.33003 |
| `r3_o2_softmax` | passed_warmup_and_launch | passed / passed / passed | 150 | 3.30467 | 3.29728 | 3.28704 | 3.31776 | 0.02809 | 0.85006 |
| `r3_o2_topk` | passed_warmup_and_launch | passed / passed / passed | 150 | 19.30142 | 19.30240 | 19.25120 | 19.32288 | 0.02051 | 0.10626 |

`r0_baseline_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`; SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`; SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.
Exclusion: Original reference API defect; target diagnostic timing only; never replaces a repaired candidate.

`r0_baseline_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`; SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`; SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`; SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`; SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`; SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r0_baseline_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/abs.py`; SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o0_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o0_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mv.py`; SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o0_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o0_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/aminmax.py`; SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o1_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r1_o1_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r2_o0_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/conv2d.py`; SHA256 `6fc8bd5346c5041095da22110bbde6b089b4b6998548dbed32443ba360fe4bfc`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/softmax.py`; SHA256 `230da0bbbff6962102ee4ef5b1c154eb0f43bb729e7f99a0c831c259d27951c8`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/topk.py`; SHA256 `e96ce7a56ca1dfd8e3cc54721fb2ca8581249dd1fd76a19acb255f8428ada40d`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o0_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/mm.py`; SHA256 `41e0d184f5ddefcdd3367c5e987802ee0b2afa5caf593036857bd33933ef76ac`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o1_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r2_o1_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/abs.py`; SHA256 `2d8b9ab1c16d38189baf0e899d4709d6b10b733e5ab264dbf64a6ba4a211769e`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/aminmax.py`; SHA256 `f5feb48b8063fb96220bf40e93ec08b58b506ab5e7c6b8355341a512d910a12b`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/conv2d.py`; SHA256 `a7c635e03c4683ca1764f9b8750d3afbac475751b1313b427e065c710c4ffc0a`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/mm.py`; SHA256 `45212c36ae4dad87dbcb34995ded0992e1c23d89a13998e2a1e66c9698f59351`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/mv.py`; SHA256 `90c05f43f2257cdaab6888f9391f9b4518c5571c4ab76df2193cf36a12ae955a`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/softmax.py`; SHA256 `83f61181e5648d759b3a0cb8c1921a5f8658f105e08b6c84040a6d7d09e53ee3`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o0_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch0/candidates/topk.py`; SHA256 `c4afc14c801d179e6a17935628c298935fbdae78e1682304184734d26b8c7e82`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o0_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/abs.py`; SHA256 `9cf1006e2d03c2ae58701ae426b560c08c6cb4e9ff7dd812e81a9d2336accf4c`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/aminmax.py`; SHA256 `b442114d17e92f81a4b75f9f4c3c9dd7efa59878838a69e44acb8fb2021a4545`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/conv2d.py`; SHA256 `22898d7a8fd2cbaa822d6951ea5f173d6f25d9aa4501d1081a0d789943846984`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/mm.py`; SHA256 `af3d4aed5274d278dce106b6a1444c9c1200e7a3b6763e1c9be50a2ba8adf0ec`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/mv.py`; SHA256 `03cc44045c9a580edca3a02b49f8893e7b2478c44fc2907b567da98435d882d9`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/softmax.py`; SHA256 `bd3bb740f0f729841058ac110b0c153849818b0a7361b2de2dfc31b9cc2d0b0f`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o1_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch1/candidates/topk.py`; SHA256 `a2b2c7df4f276629450846c75537a0f9a513dff81df254fa10ef2a2b0e25cca9`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o1_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/abs.py`; SHA256 `179477d7d2aac64403230d3a042645fbd3f46e35d753e3ea8290dc0dbebffe51`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/aminmax.py`; SHA256 `78285ae5d3ce393ae22a0d45754609093c1b55bc0ba857333bde7b24b52b7fcf`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/conv2d.py`; SHA256 `6cc5ce28ba7dd660e4042e5bc909343c8423445842a84e2c7089d0556240a2b8`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/mm.py`; SHA256 `4b74c1f9722f23cb64211e98cb1004ebdc337698520a73d4fe4b73dad89976af`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/mv.py`; SHA256 `50a147d392b4feaaf48d9d8806677665b11193c153bdbd0c3f18e3c742349d07`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/softmax.py`; SHA256 `1fb1bc953be430fcc7593a976319e15b33707a605c361666f338bdc6dd802074`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r3_o2_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/orch2/candidates/topk.py`; SHA256 `5e69c50ec0bb883ea865c4b99136210cda2a9a60b1f25cfa694280a8b45b8057`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/runs/r3_o2_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

## judge_input

ncu 未重复尝试。原始证据 `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/logs/ncu.csv`，SHA256 `1c2f4ac197eeeddebc6971afa0d6eff938bad85cebfd1f37a0675820e05428b4`；ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1。cycles、instructions、IPC、L1/L2 misses、实际 DRAM bytes/bandwidth、SM/tensor 利用率、achieved occupancy、load/store/warp stalls 全部 unavailable。编译器 registers/shared/spills 与 launch 配置在 JSON；这些不是实测动态利用率。

静态编译信息按完整源码 SHA256、冻结目标 tensor 元数据和相同 SM80/软件/精度/缓存环境匹配复用 round1/round2；每项 reuse_provenance 保存原文件、哈希、candidate_id 和日志，metadata_recollected=false。新源码仅用一个不计时的串行进程逐项执行一次目标调用，单项异常保留。计划见 metadata-collection-plan.json。未暴露项保持缺失；这些数据均非硬件计数器。

| operator | logical bytes/call | work/call | work/byte | derived logical GB/s | derived T work/s |
|---|---:|---:|---:|---:|---:|
| abs | 8388608 | 1048576 | 0.12500 | 2467.46991 | 0.30843 |
| aminmax | 2113536 | 2097152 | 0.99225 | 842.44897 | 0.83592 |
| conv2d | 598144 | 150994944 | 252.43912 | 54.18600 | 13.67866 |
| mm | 363200 | 4915200 | 13.53304 | 136.41827 | 1.84615 |
| mv | 330048 | 327680 | 0.99283 | 157.22561 | 0.15610 |
| softmax | 4194304 | 4194304 | 1.00000 | 1276.01246 | 1.27601 |
| topk | 2097152 | None | unavailable | 123.29922 | unavailable |

胜者目标形状的编译器/launcher 资源（静态数据，非硬件动态计数器）：

| candidate | kernel | registers/thread | shared bytes/CTA | spills |
|---|---|---:|---:|---:|
| `r1_o0_abs` | `_abs_cuda_flat_kernel` | 18 | 0 | 0 |
| `r3_o2_aminmax` | `_aminmax_bm16_kernel` | 31 | 32 | 0 |
| `r3_o1_conv2d` | `_conv2d_im2col_kernel` | 25 | 0 | 0 |
| `r3_o1_conv2d` | `_conv2d_patch_gemm_kernel` | 48 | 8192 | 0 |
| `r2_o1_mm` | `_mm_o0_smalltile_kernel` | 46 | 6144 | 0 |
| `r1_o0_mv` | `_mv_o0_row_kernel` | 21 | 16 | 0 |
| `r2_o0_softmax` | `_softmax_sm80_row_kernel` | 50 | 0 | 0 |
| `r3_o0_topk` | `_topk_sm80_local_kernel` | 55 | 16 | 0 |
| `r3_o0_topk` | `_topk_sm80_merge_kernel` | 32 | 32 | 0 |

这些是逻辑 I/O 下界/graph median 推导值，不能冒称实测 DRAM 带宽。mm/mv/conv2d 计 FMA=2；abs 为 abs 次数、aminmax 为比较数、softmax 为 exp 计一次的原脚本粗估，不是 IEEE FLOPs；topk work unavailable。未测持续峰值，不能据此单独定性计算/内存瓶颈。Judge 指标不足不阻塞后续轮次。

## coverage

Manifest 中标为 non_submission_controls 的归因 control 不属于提交候选；保留在 JSON coverage.non_submission_controls 及 manifest 快照，不参与正式排名或 expected/tested 计数。

expected: `["r1_o0_abs", "r1_o1_aminmax", "r2_o0_conv2d", "r2_o1_mm", "r1_o0_mv", "r2_o0_softmax", "r2_o0_topk", "r0_baseline_abs", "r0_baseline_aminmax", "r0_baseline_conv2d", "r0_baseline_mm", "r0_baseline_mv", "r0_baseline_softmax", "r0_baseline_topk", "r3_o0_abs", "r3_o0_aminmax", "r3_o0_conv2d", "r3_o0_mm", "r3_o0_mv", "r3_o0_softmax", "r3_o0_topk", "r3_o1_abs", "r3_o1_aminmax", "r3_o1_conv2d", "r3_o1_mm", "r3_o1_mv", "r3_o1_softmax", "r3_o1_topk", "r3_o2_abs", "r3_o2_aminmax", "r3_o2_conv2d", "r3_o2_mm", "r3_o2_mv", "r3_o2_softmax", "r3_o2_topk"]`

tested: `["r0_baseline_abs", "r0_baseline_aminmax", "r0_baseline_conv2d", "r0_baseline_mm", "r0_baseline_mv", "r0_baseline_softmax", "r0_baseline_topk", "r1_o0_abs", "r1_o0_mv", "r1_o1_aminmax", "r2_o0_conv2d", "r2_o0_softmax", "r2_o0_topk", "r2_o1_mm", "r3_o0_abs", "r3_o0_aminmax", "r3_o0_conv2d", "r3_o0_mm", "r3_o0_mv", "r3_o0_softmax", "r3_o0_topk", "r3_o1_abs", "r3_o1_aminmax", "r3_o1_conv2d", "r3_o1_mm", "r3_o1_mv", "r3_o1_softmax", "r3_o1_topk", "r3_o2_abs", "r3_o2_aminmax", "r3_o2_conv2d", "r3_o2_mm", "r3_o2_mv", "r3_o2_softmax", "r3_o2_topk"]`

failed/excluded: `["r0_baseline_aminmax"]`

untested: `[]`

## artifacts 与复现

finalize 前运行 collect_metadata.py：先按完整源码/目标/环境复用本实验既有静态 metadata；其余有效候选用一个不计时进程串行采集。失败者不重新执行 kernel。正式 correctness/timing 始终逐候选独立子进程。

runner.py 保持逐字节不变；runs/<id>/results.json 是原始子进程输出，controller 的 record.json 与本轮统一 results.json 另行施加 r0 aminmax 仅诊断、不得胜出的排除规则，排名以统一结果为准。所有路径均为共享检出内 Agent 读取引用；不是已交付用户的附件。完整胜者为 `winners/<operator>.py`，逐字节复制，完整来源/哈希在 `winners.json`。主结果 `results.json` 包含全部候选、150 个原始样本、统计分布、复测、逐 block median、单位、命令、源码来源、输入/编译元数据。原始失败源码保留，错误日志无删减。

复现：从共享仓库根运行 `python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode incumbent`，随后 `--mode references`，随后 `--mode manifests`，随后 `--mode repeat`，随后 `CUDA_VISIBLE_DEVICES=0 python3 -u Experiment/PASI-597/round3/profile/collect_metadata.py`，最后运行 `python3 Experiment/PASI-597/round3/profile/finalize.py`。实际 incumbent 发现依据在 `incumbent-smoke-observed.json` 和 `runs/r1_*/`；统一已确认限制在 `known-smoke-failures.json`。每次实际完整 argv/environment/cwd 在 `runs/<candidate>/command.json`，命令汇总 `reproduce.sh`。重跑会替换 profile 产物，应先复制本目录以保存这次原始结果。

审计：没有读取 kope 目录/卡片/SQLite/历史经验库，没有调用 Kope-mem，没有记忆写入。只使用本 PASI-597 实验生成的运行缓存，没有提交/推送/PR，没有修改原始算子或候选，没有联系下一角色。未重试已知满配额附件。

## 同轮原始 r0 对照

所有原始 reference 在本轮同设备、冻结输入、计时协议下独立重测，且再次独立复测；未用历史 r0 延迟冒充同轮数据。aminmax r0 small_out 同 case/同 error 仅允许原目标诊断计时，分类 target_correctness_passed_with_legacy_api_failure，eligible=false；不授予新候选豁免。

| operator | r0 reference median us | final winner median us | r0/winner ratio | observed speedup % | noise bound % | confidence |
|---|---:|---:|---:|---:|---:|---|
| abs | 3.63520 | 3.39968 | 1.06928 | 6.92771 | 2.00000 | high on this frozen hot graph target |
| aminmax | 2.84672 | 2.50880 | 1.13469 | 13.46938 | 2.00000 | high on this frozen hot graph target |
| conv2d | 25.37472 | 11.03872 | 2.29870 | 129.87014 | 2.00000 | high on this frozen hot graph target |
| mm | 4.59776 | 2.66240 | 1.72692 | 72.69231 | 2.11615 | high on this frozen hot graph target |
| mv | 2.27328 | 2.09920 | 1.08293 | 8.29268 | 2.48414 | high on this frozen hot graph target |
| softmax | 9.71776 | 3.28704 | 2.95639 | 195.63863 | 2.00000 | high on this frozen hot graph target |
| topk | 84.80768 | 17.00864 | 4.98615 | 398.61532 | 2.00000 | high on this frozen hot graph target |

## 静态信息复用审计

本阶段不计时，也不替代独立计时或硬件计数器。逐候选复用来源及完整匹配条件见 target-compiler-metadata.json；新的单进程采集异常逐项记录。

| candidate | status | recollected | original candidate | original metadata |
|---|---|---|---|---|
| `r0_baseline_aminmax` | reused_exact_source_target_environment | False | r0_baseline_aminmax | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/target-compiler-metadata.json` |
| `r0_baseline_conv2d` | reused_exact_source_target_environment | False | r0_baseline_conv2d | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/target-compiler-metadata.json` |
| `r0_baseline_mm` | reused_exact_source_target_environment | False | r0_baseline_mm | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/target-compiler-metadata.json` |
| `r0_baseline_mv` | reused_exact_source_target_environment | False | r0_baseline_mv | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/target-compiler-metadata.json` |
| `r0_baseline_softmax` | reused_exact_source_target_environment | False | r0_baseline_softmax | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/target-compiler-metadata.json` |
| `r1_o0_abs` | reused_exact_source_target_environment | False | r1_o0_abs | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r1_o0_mv` | reused_exact_source_target_environment | False | r1_o0_mv | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r1_o1_aminmax` | reused_exact_source_target_environment | False | r1_o1_aminmax | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r2_o0_conv2d` | reused_exact_source_target_environment | False | r2_o0_conv2d | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r2_o0_softmax` | reused_exact_source_target_environment | False | r2_o0_softmax | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r2_o0_topk` | reused_exact_source_target_environment | False | r2_o0_topk | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r2_o1_mm` | reused_exact_source_target_environment | False | r2_o1_mm | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/target-compiler-metadata.json` |
| `r0_baseline_abs` | not_exposed | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r0_baseline_abs/log.txt` |
| `r0_baseline_topk` | not_exposed | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r0_baseline_topk/log.txt` |
| `r3_o0_abs` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_abs/log.txt` |
| `r3_o0_aminmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_aminmax/log.txt` |
| `r3_o0_conv2d` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_conv2d/log.txt` |
| `r3_o0_mm` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_mm/log.txt` |
| `r3_o0_mv` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_mv/log.txt` |
| `r3_o0_softmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_softmax/log.txt` |
| `r3_o0_topk` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o0_topk/log.txt` |
| `r3_o1_abs` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_abs/log.txt` |
| `r3_o1_aminmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_aminmax/log.txt` |
| `r3_o1_conv2d` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_conv2d/log.txt` |
| `r3_o1_mm` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_mm/log.txt` |
| `r3_o1_mv` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_mv/log.txt` |
| `r3_o1_softmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_softmax/log.txt` |
| `r3_o1_topk` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o1_topk/log.txt` |
| `r3_o2_abs` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_abs/log.txt` |
| `r3_o2_aminmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_aminmax/log.txt` |
| `r3_o2_conv2d` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_conv2d/log.txt` |
| `r3_o2_mm` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_mm/log.txt` |
| `r3_o2_mv` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_mv/log.txt` |
| `r3_o2_softmax` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_softmax/log.txt` |
| `r3_o2_topk` | collected | True | None | `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round3/profile/target-metadata/r3_o2_topk/log.txt` |
