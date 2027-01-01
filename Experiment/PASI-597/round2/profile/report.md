status: **ok**

iteration: **2**；全部 manifest 候选及 7 个 incumbent 已测试，未测试 0；准确数目见 coverage。

benchmark_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/benchmark`。复用 baseline 冻结输入、精度断言、CUDA graph 事件主指标；不修改原候选或 `Operator/code`。

## environment

GPU0 NVIDIA A100 80GB PCIe / SM80 / 108 SM / 40 MiB L2；UUID GPU-833ea238-61de-fb95-99d0-ac9630763afd。driver 575.57.08；Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。CPU affinity 0–7，OMP/MKL/torch 8、interop 1。未更改时钟/功耗。逐次版本、精度开关、输入 hash、命令保存在 results.json 和 runs/<candidate>/。

## 测量与正确性

主指标 graph median µs/call，越低越好。原预热 5 + 额外 20；每 graph 捕获 100 次调用，预热 replay 5 次；3 block × 50 = 150 个样本，每个样本为 100 次调用平均值。另有 eager event / 同步端到端各 150 样本。std 为 ddof=1，P95 线性插值。固定热数据，无 cache flush。graph 与 eager 输出逐位相同。候选逐个进程运行，每次启动前检查 GPU0 无其它计算进程。

额外随机种子 20270103，所有候选与 incumbent 使用相同 smoke：不同形状/dtype、dim、keepdim、out/in-place；topk 检查索引唯一、范围、精确 gather、精确值多重集合、排序，并覆盖全零/重复值/全负值/仅十个不同正数其余零/NaN-inf/全负无穷及小形状。完整逐用例状态与错误堆栈保存在 JSON/日志。

既有缺陷按本轮 incumbent 真实 smoke 重新确认：r1_o1_aminmax 的 small_out 报 Dimension out of range。仅 incumbent 标记此遗留限制；本轮新 aminmax 必须通过 small_out，否则排除。第 1 轮已修复的问题不得继续豁免。原目标断言与全部 smoke 集合及数值容差保持不变。

领先者、噪声内并列者、aminmax 接口修复者与 incumbent 另行独立复测 150 样本。新候选在两次采样中均须超出 max(2%, 2×所有比较 CV, 独立 median 漂移) 才因性能替换 incumbent；若接口修复者两次均在相同噪声内且无新增回归，按预先约定优先修复者，不宣称提速。重复数据独立保存，不静默合并。

## winner_candidate_id

| operator | winner | median µs | repeat µs | 相对 incumbent 观测速率变化 % | 相对次优观测速率变化 % | confidence |
|---|---|---:|---:|---:|---:|---|
| abs | `r1_o0_abs` | 3.39968 | 3.39968 | 0.00000 | -0.30121 | low comparative confidence; incumbent retained |
| aminmax | `r1_o1_aminmax` | 2.50880 | 2.50880 | 0.00000 | 2.04082 | incumbent retained; no new candidate proven faster; closest interface repair is near the noise boundary, so its small performance cost has low comparative confidence |
| conv2d | `r2_o0_conv2d` | 13.67040 | 13.67040 | 35.58052 | 18.50187 | high for improvement over incumbent on frozen hot graph workload |
| mm | `r2_o1_mm` | 2.66240 | 2.66240 | 16.15385 | 8.46154 | high for improvement over incumbent on frozen hot graph workload |
| mv | `r1_o0_mv` | 2.08896 | 2.08896 | 0.00000 | -2.45098 | low comparative confidence; incumbent retained |
| softmax | `r2_o0_softmax` | 3.27680 | 3.28704 | 11.56251 | 8.43750 | high for improvement over incumbent on frozen hot graph workload |
| topk | `r2_o0_topk` | 18.46272 | 18.47296 | 46.64449 | 34.60899 | high for improvement over incumbent on frozen hot graph workload |

abs: Within conservative noise bound in at least one scan; retain incumbent. Ties: ['r2_o1_abs', 'r2_o2_abs', 'r2_o0_abs']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r2_o1_abs", "incumbent_candidate_id": "r1_o0_abs", "first_latency_reduction_fraction": 0.0030120711644766596, "repeat_latency_reduction_fraction": 0.009036125831289099, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0060422543669595985, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [3.389439880847931, 3.389439880847931, 3.399679958820343], "first_incumbent_block_medians_us": [3.409920036792755, 3.399679958820343, 3.399679958820343]}`

aminmax: Incumbent has the lowest eligible primary median. Interface repairs were evaluated, but none lay within the fixed noise bound in both scans; the legacy defect remains disclosed. Ties: []. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"compatibility_repair_comparisons": [{"candidate_id": "r2_o1_aminmax", "first_relative_latency_change": 0.020408199629941892, "repeat_relative_latency_change": 0.020408199629941892, "noise_bound_fraction": 0.02, "within_noise_both": false}, {"candidate_id": "r2_o2_aminmax", "first_relative_latency_change": 0.08163267972862398, "repeat_relative_latency_change": 0.08163267972862398, "noise_bound_fraction": 0.02, "within_noise_both": false}, {"candidate_id": "r2_o0_aminmax", "first_relative_latency_change": 0.23673471181743788, "repeat_relative_latency_change": 0.24081625671051166, "noise_bound_fraction": 0.02, "within_noise_both": false}]}`

conv2d: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r2_o0_conv2d", "incumbent_candidate_id": "r1_o1_conv2d", "first_latency_reduction_fraction": 0.26243093709443577, "repeat_latency_reduction_fraction": 0.2620232120177163, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0005524903809430715, "first_fastest_block_medians_us": [13.670400381088257, 13.670400381088257, 13.670400381088257], "first_incumbent_block_medians_us": [18.529280424118042, 18.524160385131836, 18.534400463104248]}`

mm: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r2_o1_mm", "incumbent_candidate_id": "r1_o0_mm", "first_latency_reduction_fraction": 0.1390728464056914, "repeat_latency_reduction_fraction": 0.13621260145610048, "noise_bound_fraction": 0.020580672973797735, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.003311283487594907, "first_fastest_block_medians_us": [2.662400007247925, 2.662400007247925, 2.6572799682617188], "first_incumbent_block_medians_us": [3.0924800038337708, 3.0924800038337708, 3.102720081806183]}`

mv: Within conservative noise bound in at least one scan; retain incumbent. Ties: ['r2_o1_mv', 'r2_o0_mv']. Interface repairs: []; performance gain proven versus incumbent: False. Evidence: `{"fastest_candidate_id": "r2_o1_mv", "incumbent_candidate_id": "r1_o0_mv", "first_latency_reduction_fraction": 0.02450977699688839, "repeat_latency_reduction_fraction": 0.02450977699688839, "noise_bound_fraction": 0.028589032945177752, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.037760019302368, 2.037760019302368, 2.037760019302368], "first_incumbent_block_medians_us": [2.099200040102005, 2.088959962129593, 2.088959962129593]}`

softmax: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r2_o0_softmax", "incumbent_candidate_id": "r1_o0_softmax", "first_latency_reduction_fraction": 0.1036415086479543, "repeat_latency_reduction_fraction": 0.09831461845328349, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.003125023874236632, "incumbent_median_drift_fraction": 0.0028011416853497284, "first_fastest_block_medians_us": [3.2767999172210693, 3.2870399951934814, 3.2767999172210693], "first_incumbent_block_medians_us": [3.6454400420188904, 3.6556801199913025, 3.6556801199913025]}`

topk: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Interface repairs: []; performance gain proven versus incumbent: True. Evidence: `{"fastest_candidate_id": "r2_o0_topk", "incumbent_candidate_id": "r1_o0_topk", "first_latency_reduction_fraction": 0.31807869992446214, "repeat_latency_reduction_fraction": 0.3179583823788832, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0005546353959915429, "incumbent_median_drift_fraction": 0.00037812963030470215, "first_fastest_block_medians_us": [18.472959995269775, 18.472959995269775, 18.44223976135254], "first_incumbent_block_medians_us": [27.07456111907959, 27.07456111907959, 27.07456111907959]}`

## 每候选统计、构建和正确性

| candidate_id | build | target / smoke regression | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r1_o0_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.40412 | 3.39968 | 3.37920 | 3.43040 | 0.01427 | 0.41933 |
| `r1_o0_mm` | passed_warmup_and_launch | passed / passed | 150 | 3.10040 | 3.09248 | 3.09248 | 3.10272 | 0.02680 | 0.86432 |
| `r1_o0_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.09574 | 2.08896 | 2.08896 | 2.09920 | 0.02659 | 1.26859 |
| `r1_o0_softmax` | passed_warmup_and_launch | passed / passed | 150 | 3.65517 | 3.65568 | 3.63520 | 3.66592 | 0.02736 | 0.74856 |
| `r1_o0_topk` | passed_warmup_and_launch | passed / passed | 150 | 27.08210 | 27.07456 | 27.05408 | 27.13600 | 0.02753 | 0.10165 |
| `r1_o1_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.51155 | 2.50880 | 2.49856 | 2.51904 | 0.02029 | 0.80780 |
| `r1_o1_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 18.53404 | 18.53440 | 18.49344 | 18.57638 | 0.03022 | 0.16306 |
| `r2_o0_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.43954 | 3.44064 | 3.42016 | 3.45088 | 0.01219 | 0.35441 |
| `r2_o0_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 3.10318 | 3.10272 | 3.09248 | 3.11296 | 0.01956 | 0.63026 |
| `r2_o0_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 13.67573 | 13.67040 | 13.64992 | 13.69088 | 0.01631 | 0.11930 |
| `r2_o0_mm` | passed_warmup_and_launch | passed / passed | 150 | 3.22843 | 3.22560 | 3.21536 | 3.23584 | 0.02641 | 0.81790 |
| `r2_o0_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.13142 | 2.12992 | 2.11968 | 2.12992 | 0.02714 | 1.27344 |
| `r2_o0_softmax` | passed_warmup_and_launch | passed / passed | 150 | 3.28451 | 3.27680 | 3.27680 | 3.28704 | 0.02827 | 0.86080 |
| `r2_o0_topk` | passed_warmup_and_launch | passed / passed | 150 | 18.46439 | 18.46272 | 18.42176 | 18.48320 | 0.02519 | 0.13642 |
| `r2_o1_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.39479 | 3.38944 | 3.36896 | 3.42016 | 0.01379 | 0.40609 |
| `r2_o1_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.56250 | 2.56000 | 2.54976 | 2.57024 | 0.02036 | 0.79448 |
| `r2_o1_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 16.21563 | 16.19968 | 16.15872 | 16.26675 | 0.04118 | 0.25397 |
| `r2_o1_mm` | passed_warmup_and_launch | passed / passed | 150 | 2.66065 | 2.66240 | 2.65216 | 2.66240 | 0.02633 | 0.98965 |
| `r2_o1_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.04001 | 2.03776 | 2.02752 | 2.04800 | 0.02687 | 1.31702 |
| `r2_o1_softmax` | passed_warmup_and_launch | passed / passed | 150 | 5.84685 | 5.84704 | 5.83680 | 5.85728 | 0.02693 | 0.46055 |
| `r2_o1_topk` | passed_warmup_and_launch | passed / passed | 150 | 29.15799 | 29.15328 | 29.13280 | 29.17376 | 0.01878 | 0.06440 |
| `r2_o2_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.40260 | 3.39968 | 3.37920 | 3.42016 | 0.01532 | 0.45020 |
| `r2_o2_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.71919 | 2.71360 | 2.70336 | 2.72384 | 0.01948 | 0.71635 |
| `r2_o2_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 18.46496 | 18.48320 | 18.39104 | 18.50368 | 0.04215 | 0.22825 |
| `r2_o2_mm` | passed_warmup_and_launch | passed / passed | 150 | 2.89025 | 2.88768 | 2.87744 | 2.89792 | 0.02605 | 0.90127 |
| `r2_o2_mv` | failed | not_run / not_run | 0 | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |
| `r2_o2_softmax` | passed_warmup_and_launch | passed / passed | 150 | 3.55231 | 3.55328 | 3.54304 | 3.55891 | 0.02681 | 0.75475 |
| `r2_o2_topk` | passed_warmup_and_launch | passed / passed | 150 | 24.84045 | 24.85248 | 24.77056 | 24.86835 | 0.03210 | 0.12924 |

`r1_o0_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/abs.py`; SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mm.py`; SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mv.py`; SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/softmax.py`; SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/topk.py`; SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o0_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/aminmax.py`; SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o1_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o1_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r1_o1_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/conv2d.py`; SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o1_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r1_o1_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/abs.py`; SHA256 `bd94bf730e08bdc79099ae744e377624eb0ff869189bad97673ca0ec5fb46433`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/aminmax.py`; SHA256 `592067126320ee664f01f18e429ad46419f53fed3e5841dff6866baad9505792`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/conv2d.py`; SHA256 `6fc8bd5346c5041095da22110bbde6b089b4b6998548dbed32443ba360fe4bfc`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/mm.py`; SHA256 `2eb0988418a4854b266e31b574ad45b5b6add26d7aec02ad6a6c28595a2f08f0`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/mv.py`; SHA256 `dc30610d55041e6e373c0473354afd45ae4fdf5aaa886cf79f37fd46e2f1de6c`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/softmax.py`; SHA256 `230da0bbbff6962102ee4ef5b1c154eb0f43bb729e7f99a0c831c259d27951c8`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o0_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch0/candidates/topk.py`; SHA256 `e96ce7a56ca1dfd8e3cc54721fb2ca8581249dd1fd76a19acb255f8428ada40d`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o0_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/abs.py`; SHA256 `c07cbefc75ad23c0168ef0ec6fae6a30c0186804269a03ba161d4e0c2006ad04`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/aminmax.py`; SHA256 `643c02a379b806d854ac01b9a7dea3eb9220c4dfd18fdfec76ef2bd5ac1a1f07`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/conv2d.py`; SHA256 `66731a9c5a9a50ff55946fbcd1775a5169457620a33e04ab1a5b4ef8cebec3d4`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/mm.py`; SHA256 `41e0d184f5ddefcdd3367c5e987802ee0b2afa5caf593036857bd33933ef76ac`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/mv.py`; SHA256 `e46a16cb8baa84e0569b80e1c146ace5ab0840fd3d04d97c147af51dfce1ca49`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/softmax.py`; SHA256 `4448dbb14b1f078529d895fbcbb9e56c6f43ad10773525d330271dddfd59bb3b`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o1_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch1/candidates/topk.py`; SHA256 `92694495021f3dcc9ce0d5ed4f8bcbd6b8f320259d6a021ff115116ada4868d8`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o1_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/abs.py`; SHA256 `e422ee56ed29c1d12953289fa54b6e44e7e1f7f134b9c9591747f7bc7201d597`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/aminmax.py`; SHA256 `5f1d7551d43d267fd9aa8078d94a00044d6544270d06e2dc526eb5413b3cbf95`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/conv2d.py`; SHA256 `bbc937fcfd95b4895a8c17b8120f4635dbe0b968094a06570e936947a02643b4`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/mm.py`; SHA256 `4e90a8511a15fc1511c6b2582697eccfe6df32564879b1a7ed6a11de92126440`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/mv.py`; SHA256 `2b1eb128324f43a36f2b2a5c087a424e3b0aa5097bca7d7d7356c8d73d426e6b`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.
Error: `PTXAS error: Internal Triton PTX codegen error
`ptxas` stderr:
ptxas /tmp/multica-task-3236250333/tmpiritcbez.ptx, line 94; error   : Modifier '.evict_last' cannot be combined with modifier '.ca'
ptxas fatal   : Ptx assembly aborted due to errors

Repro command: /home/root-h3c/.local/lib/python3.10/site-packages/triton/backends/nvidia/bin/ptxas -lineinfo -v --regAllocOptLevel=2 --gpu-name=sm_80 /tmp/multica-task-3236250333/tmpiritcbez.ptx -o /tmp/multica-task-3236250333/tmpiritcbez.ptx.o
`.

`r2_o2_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/softmax.py`; SHA256 `0e7c5329d431de1c8ab5827b799e54a3ef3cee486f18b9d1f35496a2d2a4f75f`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r2_o2_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/orch2/candidates/topk.py`; SHA256 `5f3be50ffce7c6c6f8acfeaf6d5bd44adb9e857123c15548e58c71ff0e73e485`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round2/profile/runs/r2_o2_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

## judge_input

ncu 未重复尝试。原始证据 `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/logs/ncu.csv`，SHA256 `1c2f4ac197eeeddebc6971afa0d6eff938bad85cebfd1f37a0675820e05428b4`；ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1。cycles、instructions、IPC、L1/L2 misses、实际 DRAM bytes/bandwidth、SM/tensor 利用率、achieved occupancy、load/store/warp stalls 全部 unavailable。编译器 registers/shared/spills 与 launch 配置在 JSON；这些不是实测动态利用率。

另一个不计时的独立串行子进程对每个有效候选仅执行一次冻结目标调用，从本进程 JIT/device cache 读取目标专属编译元数据，见 `target-compiler-metadata.json` 和 `target-metadata/<candidate>/log.txt`；没有运行 ncu。原统计行的 launch_metadata 可能包括 smoke 编译，应优先使用 target_compiler_metadata。

| operator | logical bytes/call | work/call | work/byte | derived logical GB/s | derived T work/s |
|---|---:|---:|---:|---:|---:|
| abs | 8388608 | 1048576 | 0.12500 | 2467.46991 | 0.30843 |
| aminmax | 2113536 | 2097152 | 0.99225 | 842.44897 | 0.83592 |
| conv2d | 598144 | 150994944 | 252.43912 | 43.75468 | 11.04539 |
| mm | 363200 | 4915200 | 13.53304 | 136.41827 | 1.84615 |
| mv | 330048 | 327680 | 0.99283 | 157.99633 | 0.15686 |
| softmax | 4194304 | 4194304 | 1.00000 | 1280.00003 | 1.28000 |
| topk | 2097152 | None | unavailable | 113.58846 | unavailable |

胜者目标形状的编译器/launcher 资源（静态数据，非硬件动态计数器）：

| candidate | kernel | registers/thread | shared bytes/CTA | spills |
|---|---|---:|---:|---:|
| `r1_o0_abs` | `_abs_cuda_flat_kernel` | 18 | 0 | 0 |
| `r1_o1_aminmax` | `_aminmax_bm16_kernel` | 32 | 32 | 0 |
| `r2_o0_conv2d` | `_conv2d_im2col_kernel` | 25 | 0 | 0 |
| `r2_o0_conv2d` | `_conv2d_patch_gemm_kernel` | 40 | 4096 | 0 |
| `r2_o1_mm` | `_mm_o0_smalltile_kernel` | 46 | 6144 | 0 |
| `r1_o0_mv` | `_mv_o0_row_kernel` | 21 | 16 | 0 |
| `r2_o0_softmax` | `_softmax_sm80_row_kernel` | 50 | 0 | 0 |
| `r2_o0_topk` | `_topk_sm80_local_kernel` | 55 | 16 | 0 |
| `r2_o0_topk` | `_topk_sm80_merge_kernel` | 48 | 64 | 0 |

这些是逻辑 I/O 下界/graph median 推导值，不能冒称实测 DRAM 带宽。mm/mv/conv2d 计 FMA=2；abs 为 abs 次数、aminmax 为比较数、softmax 为 exp 计一次的原脚本粗估，不是 IEEE FLOPs；topk work unavailable。未测持续峰值，不能据此单独定性计算/内存瓶颈。Judge 指标不足不阻塞后续轮次。

## coverage

expected: `["r1_o0_abs", "r1_o1_aminmax", "r1_o1_conv2d", "r1_o0_mm", "r1_o0_mv", "r1_o0_softmax", "r1_o0_topk", "r2_o0_abs", "r2_o0_aminmax", "r2_o0_conv2d", "r2_o0_mm", "r2_o0_mv", "r2_o0_softmax", "r2_o0_topk", "r2_o1_abs", "r2_o1_aminmax", "r2_o1_conv2d", "r2_o1_mm", "r2_o1_mv", "r2_o1_softmax", "r2_o1_topk", "r2_o2_abs", "r2_o2_aminmax", "r2_o2_conv2d", "r2_o2_mm", "r2_o2_mv", "r2_o2_softmax", "r2_o2_topk"]`

tested: `["r1_o0_abs", "r1_o0_mm", "r1_o0_mv", "r1_o0_softmax", "r1_o0_topk", "r1_o1_aminmax", "r1_o1_conv2d", "r2_o0_abs", "r2_o0_aminmax", "r2_o0_conv2d", "r2_o0_mm", "r2_o0_mv", "r2_o0_softmax", "r2_o0_topk", "r2_o1_abs", "r2_o1_aminmax", "r2_o1_conv2d", "r2_o1_mm", "r2_o1_mv", "r2_o1_softmax", "r2_o1_topk", "r2_o2_abs", "r2_o2_aminmax", "r2_o2_conv2d", "r2_o2_mm", "r2_o2_mv", "r2_o2_softmax", "r2_o2_topk"]`

failed/excluded: `["r2_o2_mv"]`

untested: `[]`

## artifacts 与复现

finalize 前通过 `collect_metadata.py` 逐个独立子进程读取有效候选的目标编译元数据，原命令保存在 target-metadata/<candidate>/command.json。每次仅一次冻结目标调用，不计入延迟样本；正确性失败者不重新执行 kernel。

所有路径均为共享检出内 Agent 读取引用；不是已交付用户的附件。完整胜者为 `winners/<operator>.py`，逐字节复制，完整来源/哈希在 `winners.json`。主结果 `results.json` 包含全部候选、150 个原始样本、统计分布、复测、逐 block median、单位、命令、源码来源、输入/编译元数据。原始失败源码保留，错误日志无删减。

复现：从共享仓库根运行 `python3 -u Experiment/PASI-597/round2/profile/evaluate.py --mode incumbent`，随后 `--mode manifests`，随后 `--mode repeat`，随后 `CUDA_VISIBLE_DEVICES=0 python3 -u Experiment/PASI-597/round2/profile/collect_metadata.py`，最后运行 `python3 Experiment/PASI-597/round2/profile/finalize.py`。实际 incumbent 发现依据在 `incumbent-smoke-observed.json` 和 `runs/r1_*/`；统一已确认限制在 `known-smoke-failures.json`。每次实际完整 argv/environment/cwd 在 `runs/<candidate>/command.json`，命令汇总 `reproduce.sh`。重跑会替换 profile 产物，应先复制本目录以保存这次原始结果。

审计：没有读取 kope 目录/卡片/SQLite/历史经验库，没有调用 Kope-mem，没有记忆写入。只使用本 PASI-597 实验生成的运行缓存，没有提交/推送/PR，没有修改原始算子或候选，没有联系下一角色。未重试已知满配额附件。
