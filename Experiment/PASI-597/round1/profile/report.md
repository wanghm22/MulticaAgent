status: **ok**

iteration: **1**；21 个新候选 + 7 个 incumbent 已全部测试，未测试 0。

benchmark_source: `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/benchmark`。复用 baseline 冻结输入、精度断言、CUDA graph 事件主指标；不修改原候选或 `Operator/code`。

## environment

GPU0 NVIDIA A100 80GB PCIe / SM80 / 108 SM / 40 MiB L2；UUID GPU-833ea238-61de-fb95-99d0-ac9630763afd。driver 575.57.08；Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。CPU affinity 0–7，OMP/MKL/torch 8、interop 1。未更改时钟/功耗。逐次版本、精度开关、输入 hash、命令保存在 results.json 和 runs/<candidate>/。

## 测量与正确性

主指标 graph median µs/call，越低越好。原预热 5 + 额外 20；每 graph 捕获 100 次调用，预热 replay 5 次；3 block × 50 = 150 个样本，每个样本为 100 次调用平均值。另有 eager event / 同步端到端各 150 样本。std 为 ddof=1，P95 线性插值。固定热数据，无 cache flush。graph 与 eager 输出逐位相同。候选逐个进程运行，每次启动前检查 GPU0 无其它计算进程。

额外随机种子 20270103，所有候选与 incumbent 使用相同 smoke：不同形状/dtype、dim、keepdim、out/in-place；topk 检查索引唯一、范围、精确 gather、精确值多重集合、排序，并覆盖全零/重复值/全负值/仅十个不同正数其余零/NaN-inf/全负无穷及小形状。完整逐用例状态与错误堆栈保存在 JSON/日志。

既有缺陷：baseline aminmax 的 `small_out` 报 Dimension out of range。原目标和其它 smoke 通过。本轮只将相同用例、相同错误标为既有 API 限制；不宣称完整 API 通过或已修复。新回归及任何原目标断言失败均排除。数值容差没有放宽。

领先者、噪声内并列者与 incumbent 另行独立复测 150 样本。新候选在两次采样中均须超出 max(2%, 2×所有比较 CV, 独立 median 漂移) 才替换 incumbent。重复数据独立保存，不静默合并。

## winner_candidate_id

| operator | winner | median µs | repeat µs | 相对同轮 incumbent 加速 % | 对次优加速 % | confidence |
|---|---|---:|---:|---:|---:|---|
| abs | `r1_o0_abs` | 3.38944 | 3.38944 | 6.94864 | 6.94864 | high for improvement over incumbent on frozen hot graph workload |
| aminmax | `r1_o1_aminmax` | 2.50880 | 2.50880 | 13.06123 | 4.48979 | high for improvement over incumbent on frozen hot graph workload |
| conv2d | `r1_o1_conv2d` | 18.56512 | 18.56512 | 36.62438 | 36.62438 | high for improvement over incumbent on frozen hot graph workload |
| mm | `r1_o0_mm` | 3.08224 | 3.08224 | 49.16944 | 12.62458 | high for improvement over incumbent on frozen hot graph workload |
| mv | `r1_o0_mv` | 2.08896 | 2.08896 | 8.82353 | 5.39216 | high for improvement over incumbent on frozen hot graph workload |
| softmax | `r1_o0_softmax` | 3.64544 | 3.64544 | 166.29213 | 4.21348 | high for improvement over incumbent on frozen hot graph workload |
| topk | `r1_o0_topk` | 27.06432 | 27.06432 | 212.75065 | 55.05107 | high for improvement over incumbent on frozen hot graph workload |

abs: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o0_abs", "incumbent_candidate_id": "r0_baseline_abs", "first_latency_reduction_fraction": 0.06497175489608242, "repeat_latency_reduction_fraction": 0.06497175489608242, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [3.389439880847931, 3.389439880847931, 3.3792001008987427], "first_incumbent_block_medians_us": [3.624959886074066, 3.624959886074066, 3.624959886074066]}`

aminmax: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o1_aminmax", "incumbent_candidate_id": "r0_baseline_aminmax", "first_latency_reduction_fraction": 0.11552349908296666, "repeat_latency_reduction_fraction": 0.11552349908296666, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.5088000297546387, 2.5088000297546387, 2.5088000297546387], "first_incumbent_block_medians_us": [2.836480140686035, 2.8416000306606293, 2.836480140686035]}`

conv2d: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o1_conv2d", "incumbent_candidate_id": "r0_baseline_conv2d", "first_latency_reduction_fraction": 0.2680662291794228, "repeat_latency_reduction_fraction": 0.2680662291794228, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [18.56511950492859, 18.56511950492859, 18.56511950492859], "first_incumbent_block_medians_us": [25.364480018615723, 25.364480018615723, 25.364480018615723]}`

mm: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o0_mm", "incumbent_candidate_id": "r0_baseline_mm", "first_latency_reduction_fraction": 0.3296214175146587, "repeat_latency_reduction_fraction": 0.331111115710235, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.002227123563516953, "first_fastest_block_medians_us": [3.0822399258613586, 3.0822399258613586, 3.0822399258613586], "first_incumbent_block_medians_us": [4.5977601408958435, 4.5977601408958435, 4.5977601408958435]}`

mv: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o0_mv", "incumbent_candidate_id": "r0_baseline_mv", "first_latency_reduction_fraction": 0.08108110765506771, "repeat_latency_reduction_fraction": 0.08108110765506771, "noise_bound_fraction": 0.02416140927575492, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [2.088959962129593, 2.088959962129593, 2.088959962129593], "first_incumbent_block_medians_us": [2.2732800245285034, 2.2732800245285034, 2.2732800245285034]}`

softmax: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o0_softmax", "incumbent_candidate_id": "r0_baseline_softmax", "first_latency_reduction_fraction": 0.6244725698240188, "repeat_latency_reduction_fraction": 0.6244725698240188, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0, "first_fastest_block_medians_us": [3.6454400420188904, 3.6454400420188904, 3.6454400420188904], "first_incumbent_block_medians_us": [9.707520008087158, 9.707520008087158, 9.707520008087158]}`

topk: Both independent scans beat incumbent beyond conservative noise bound; no correctness regression. Ties: []. Evidence: `{"fastest_candidate_id": "r1_o0_topk", "incumbent_candidate_id": "r0_baseline_topk", "first_latency_reduction_fraction": 0.680256462979759, "repeat_latency_reduction_fraction": 0.6802177672236649, "noise_bound_fraction": 0.02, "fastest_median_drift_fraction": 0.0, "incumbent_median_drift_fraction": 0.0001210065855073994, "first_fastest_block_medians_us": [27.064321041107178, 27.07456111907959, 27.064321041107178], "first_incumbent_block_medians_us": [84.65408325195312, 84.64384078979492, 84.64384078979492]}`

## 每候选统计、构建和正确性

| candidate_id | build | target / smoke regression | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r0_baseline_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.62771 | 3.62496 | 3.60448 | 3.64544 | 0.01285 | 0.35422 |
| `r0_baseline_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.84280 | 2.83648 | 2.82624 | 2.84672 | 0.02090 | 0.73512 |
| `r0_baseline_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 25.36966 | 25.36448 | 25.34400 | 25.38496 | 0.01856 | 0.07317 |
| `r0_baseline_mm` | passed_warmup_and_launch | passed / passed | 150 | 4.59960 | 4.59776 | 4.58752 | 4.60800 | 0.02498 | 0.54302 |
| `r0_baseline_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.27218 | 2.27328 | 2.26304 | 2.27328 | 0.02587 | 1.13858 |
| `r0_baseline_softmax` | passed_warmup_and_launch | passed / passed | 150 | 9.71362 | 9.70752 | 9.69728 | 9.72339 | 0.02655 | 0.27330 |
| `r0_baseline_topk` | passed_warmup_and_launch | passed / passed | 150 | 84.64889 | 84.64384 | 84.57216 | 84.69504 | 0.03323 | 0.03925 |
| `r1_o0_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.38828 | 3.38944 | 3.34848 | 3.40992 | 0.01653 | 0.48775 |
| `r1_o0_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.90845 | 2.90816 | 2.89792 | 2.91840 | 0.01998 | 0.68684 |
| `r1_o0_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 41.21514 | 41.19552 | 41.16480 | 41.34912 | 0.06258 | 0.15183 |
| `r1_o0_mm` | passed_warmup_and_launch | passed / passed | 150 | 3.08437 | 3.08224 | 3.07200 | 3.09248 | 0.02593 | 0.84053 |
| `r1_o0_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.09205 | 2.08896 | 2.07872 | 2.09920 | 0.02471 | 1.18117 |
| `r1_o0_softmax` | passed_warmup_and_launch | passed / passed | 150 | 3.64998 | 3.64544 | 3.63520 | 3.65568 | 0.02599 | 0.71203 |
| `r1_o0_topk` | passed_warmup_and_launch | passed / passed | 150 | 27.07071 | 27.06432 | 27.05408 | 27.08480 | 0.01768 | 0.06529 |
| `r1_o1_abs` | passed_warmup_and_launch | passed / passed | 150 | 3.96297 | 3.96288 | 3.94240 | 3.97312 | 0.01216 | 0.30680 |
| `r1_o1_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.51103 | 2.50880 | 2.49856 | 2.51904 | 0.01957 | 0.77937 |
| `r1_o1_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 18.56880 | 18.56512 | 18.53440 | 18.59123 | 0.02345 | 0.12628 |
| `r1_o1_mm` | passed_warmup_and_launch | passed / passed | 150 | 3.47504 | 3.47136 | 3.46112 | 3.48160 | 0.03616 | 1.04061 |
| `r1_o1_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.97788 | 2.96960 | 2.96960 | 2.97984 | 0.03112 | 1.04487 |
| `r1_o1_softmax` | passed_warmup_and_launch | passed / passed | 150 | 3.80413 | 3.79904 | 3.78880 | 3.80928 | 0.02569 | 0.67528 |
| `r1_o1_topk` | passed_warmup_and_launch | passed / passed | 150 | 126.99939 | 127.00672 | 126.81216 | 127.08864 | 0.06013 | 0.04735 |
| `r1_o2_abs` | passed_warmup_and_launch | passed / passed | 150 | 4.20781 | 4.20864 | 4.15744 | 4.24499 | 0.02497 | 0.59350 |
| `r1_o2_aminmax` | passed_warmup_and_launch | passed / passed | 150 | 2.62650 | 2.62144 | 2.61120 | 2.63168 | 0.02116 | 0.80546 |
| `r1_o2_conv2d` | passed_warmup_and_launch | passed / passed | 150 | 30.14855 | 30.14656 | 30.11584 | 30.16704 | 0.02168 | 0.07192 |
| `r1_o2_mm` | passed_warmup_and_launch | passed / passed | 150 | 3.74730 | 3.74784 | 3.72736 | 3.75808 | 0.02537 | 0.67702 |
| `r1_o2_mv` | passed_warmup_and_launch | passed / passed | 150 | 2.20056 | 2.20160 | 2.19136 | 2.20723 | 0.02559 | 1.16307 |
| `r1_o2_softmax` | passed_warmup_and_launch | passed / passed | 150 | 4.62003 | 4.61824 | 4.60800 | 4.62848 | 0.02732 | 0.59130 |
| `r1_o2_topk` | passed_warmup_and_launch | passed / passed | 150 | 41.96304 | 41.96352 | 41.93280 | 41.97376 | 0.02620 | 0.06242 |

`r0_baseline_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/abs.py`; SHA256 `545d2b5b6360e0d0772629945b5ee1e284c9388ac59aaaa405d23ff56a119dd2`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/aminmax.py`; SHA256 `a9009c4ba4c172cfa6335071931e786daa9e07cfda92a9d07eb846ebf6fd0b90`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r0_baseline_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/conv2d.py`; SHA256 `a374071909abc404fc3eef5854b84307124007e983b392f765b6d62c588ed150`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mm.py`; SHA256 `ccd07ceb4981b141a93fce3a0c2bba900317dff696727588f9714a8cce64bd14`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/mv.py`; SHA256 `65278ffe8287c898862cdf510b827cefa07f4d1f6cbe8f536804a7b089fd0ec9`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/softmax.py`; SHA256 `981171186ae454b595fc21ae357eab9529fb9d6cfcf7b9c2b78f19b691617c2a`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r0_baseline_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/source/Operator/code/topk.py`; SHA256 `7d78a0c7cc3d99660775f9f49721fdc39363e59e8e29a28dfcc6d951f187250f`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r0_baseline_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/abs.py`; SHA256 `503b070275e05dd76a3a9337a1025c45efb25fd992ea57064aa0644fd741e621`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/aminmax.py`; SHA256 `a47b1cdce8413465e2881a5627a560a57ae64607fe93e2bf50559430a26db5f0`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r1_o0_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/conv2d.py`; SHA256 `f92bd55c6420d4e3f623e6ab010d9a4bd5023d936ef94f02b00945f2e2ecba80`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mm.py`; SHA256 `df9a8835797798f2a7e907e69b62946ceb80de3d698351eabf83d0b08ea15c49`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/mv.py`; SHA256 `cf671eee5dc16acb126242186b4329b1dbeb33489359b0fc24b6d34f3c924eba`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/softmax.py`; SHA256 `577edf555889487ea7ca670c03480c68b5f28275018f734fa109723a72277888`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o0_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch0/candidates/topk.py`; SHA256 `38f7ce9d1ceccb402c3c2723803c8898cd9dca79f79a1559cf026992ffb82039`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o0_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/abs.py`; SHA256 `c42440e489a99edffd5d9d3124ab446be1a8ff632d255b1a7fc37553de2c18e7`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/aminmax.py`; SHA256 `8371e572ca0200754a35109d7939058e0491ed1ca081b9c22259cfeeda0e5eca`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r1_o1_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/conv2d.py`; SHA256 `0a6f3ad4eaf968dad4f1a74d6591e34fbe53941bedc842ff3358ee13317867cb`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/mm.py`; SHA256 `dfafe43654f56423d111fa713fcf602299c640738b9f6f491f5384d0f32f4133`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/mv.py`; SHA256 `3c911c324e801f17abb72d138d0369a4ea19519dbaf6ade2e9c69dbded4c3bea`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/softmax.py`; SHA256 `411cbaf9608bce068d6e8a62cc2c4743f8874c1ee1ba6a2c0eb72a4dd3ddb010`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o1_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch1/candidates/topk.py`; SHA256 `36bd3cab41482a3b34a15a850316bf7e5bc7dbf32c9e4ee9dd6d82852b05ae44`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o1_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_abs`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/abs.py`; SHA256 `dd2a69249840e3c4d79387debdf46734bd1b45fa261d0c6d9eb7a93dab02168c`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_abs/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_abs/logs/abs.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_aminmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/aminmax.py`; SHA256 `f9554032a742f402c42ee14b0fd454f3720b494cad7d2c1a2318da8006bedc97`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_aminmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_aminmax/logs/aminmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[{"name": "small_out", "error": "Dimension out of range (expected to be in range of [-1, 0], but got 1)"}]`.

`r1_o2_conv2d`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/conv2d.py`; SHA256 `c7c180b5636ea91262644126b3a4e421f616a127aae6339c5ddac56b0bf1e8eb`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_conv2d/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_conv2d/logs/conv2d.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_mm`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/mm.py`; SHA256 `0acb05c003e3fb95890b0e0464113b5cb73bb6079baed843219ed312e55b910d`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_mm/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_mm/logs/mm.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_mv`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/mv.py`; SHA256 `eeae2eb7b2c32a4a939d278cad4a29bc6de1743e807e2dc1830cb5bdc97edaae`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_mv/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_mv/logs/mv.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_softmax`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/softmax.py`; SHA256 `43568a34d660a71201d0a713d1518d6788d590bd89fbd58192a60c272a53dff4`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_softmax/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_softmax/logs/softmax.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

`r1_o2_topk`: source `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2/candidates/topk.py`; SHA256 `47986fbfec737bf93733a5afa742826c6f26f187069ecdbda37544d82f8a2d88`; command `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_topk/command.json`; log `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/profile/runs/r1_o2_topk/logs/topk.log`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `[]`.

## judge_input

ncu 未重复尝试。原始证据 `/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline/logs/ncu.csv`，SHA256 `1c2f4ac197eeeddebc6971afa0d6eff938bad85cebfd1f37a0675820e05428b4`；ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1。cycles、instructions、IPC、L1/L2 misses、实际 DRAM bytes/bandwidth、SM/tensor 利用率、achieved occupancy、load/store/warp stalls 全部 unavailable。编译器 registers/shared/spills 与 launch 配置在 JSON；这些不是实测动态利用率。

另一个不计时的串行进程对每候选仅执行一次冻结目标调用，从本进程 JIT/device cache 读取目标专属编译元数据，见 `target-compiler-metadata.json` 和 `target-metadata/<candidate>/log.txt`；没有运行 ncu。原统计行的 launch_metadata 可能包括 smoke 编译，应优先使用 target_compiler_metadata。

| operator | logical bytes/call | work/call | work/byte | derived logical GB/s | derived T work/s |
|---|---:|---:|---:|---:|---:|
| abs | 8388608 | 1048576 | 0.12500 | 2474.92456 | 0.30937 |
| aminmax | 2113536 | 2097152 | 0.99225 | 842.44897 | 0.83592 |
| conv2d | 598144 | 150994944 | 252.43912 | 32.21870 | 8.13326 |
| mm | 363200 | 4915200 | 13.53304 | 117.83638 | 1.59468 |
| mv | 330048 | 327680 | 0.99283 | 157.99633 | 0.15686 |
| softmax | 4194304 | 4194304 | 1.00000 | 1150.56178 | 1.15056 |
| topk | 2097152 | None | unavailable | 77.48770 | unavailable |

胜者目标形状的编译器/launcher 资源（静态数据，非硬件动态计数器）：

| candidate | kernel | registers/thread | shared bytes/CTA | spills |
|---|---|---:|---:|---:|
| `r1_o0_abs` | `_abs_cuda_flat_kernel` | 18 | 0 | 0 |
| `r1_o1_aminmax` | `_aminmax_bm16_kernel` | 32 | 32 | 0 |
| `r1_o1_conv2d` | `_conv2d_im2col_kernel` | 31 | 0 | 0 |
| `r1_o1_conv2d` | `_conv2d_patch_gemm_kernel` | 40 | 4096 | 0 |
| `r1_o0_mm` | `_mm_o0_smalltile_kernel` | 32 | 3072 | 0 |
| `r1_o0_mv` | `_mv_o0_row_kernel` | 21 | 16 | 0 |
| `r1_o0_softmax` | `_softmax_sm80_row_kernel` | 22 | 16 | 0 |
| `r1_o0_topk` | `_topk_sm80_local_kernel` | 96 | 32 | 0 |
| `r1_o0_topk` | `_topk_sm80_merge_kernel` | 48 | 64 | 0 |

这些是逻辑 I/O 下界/graph median 推导值，不能冒称实测 DRAM 带宽。mm/mv/conv2d 计 FMA=2；abs 为 abs 次数、aminmax 为比较数、softmax 为 exp 计一次的原脚本粗估，不是 IEEE FLOPs；topk work unavailable。未测持续峰值，不能据此单独定性计算/内存瓶颈。Judge 指标不足不阻塞后续轮次。

## coverage

expected: `["r0_baseline_abs", "r0_baseline_aminmax", "r0_baseline_conv2d", "r0_baseline_mm", "r0_baseline_mv", "r0_baseline_softmax", "r0_baseline_topk", "r1_o0_abs", "r1_o0_aminmax", "r1_o0_conv2d", "r1_o0_mm", "r1_o0_mv", "r1_o0_softmax", "r1_o0_topk", "r1_o1_abs", "r1_o1_aminmax", "r1_o1_conv2d", "r1_o1_mm", "r1_o1_mv", "r1_o1_softmax", "r1_o1_topk", "r1_o2_abs", "r1_o2_aminmax", "r1_o2_conv2d", "r1_o2_mm", "r1_o2_mv", "r1_o2_softmax", "r1_o2_topk"]`

tested: `["r0_baseline_abs", "r0_baseline_aminmax", "r0_baseline_conv2d", "r0_baseline_mm", "r0_baseline_mv", "r0_baseline_softmax", "r0_baseline_topk", "r1_o0_abs", "r1_o0_aminmax", "r1_o0_conv2d", "r1_o0_mm", "r1_o0_mv", "r1_o0_softmax", "r1_o0_topk", "r1_o1_abs", "r1_o1_aminmax", "r1_o1_conv2d", "r1_o1_mm", "r1_o1_mv", "r1_o1_softmax", "r1_o1_topk", "r1_o2_abs", "r1_o2_aminmax", "r1_o2_conv2d", "r1_o2_mm", "r1_o2_mv", "r1_o2_softmax", "r1_o2_topk"]`

failed/excluded: `[]`

untested: `[]`

## artifacts 与复现

finalize 前还需读取目标编译器元数据：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 taskset -c 0-7 python3 -u Experiment/PASI-597/round1/profile/compiler_metadata.py`。该额外调用不计入延迟样本。

所有路径均为共享检出内 Agent 读取引用；不是已交付用户的附件。完整胜者为 `winners/<operator>.py`，逐字节复制，完整来源/哈希在 `winners.json`。主结果 `results.json` 包含全部候选、150 个原始样本、统计分布、复测、逐 block median、单位、命令、源码来源、输入/编译元数据。原始失败源码保留，错误日志无删减。

复现：从共享仓库根运行 `python3 -u Experiment/PASI-597/round1/profile/evaluate.py --mode incumbent`，随后 `--mode manifests`，随后 `--mode repeat`，最后运行 `python3 Experiment/PASI-597/round1/profile/finalize.py`。初始 incumbent 发现日志在 `incumbent/`；统一已确认限制在 `known-smoke-failures.json`。每次实际完整 argv/environment/cwd 在 `runs/<candidate>/command.json`，命令汇总 `reproduce.sh`。重跑会替换 profile 产物，应先复制本目录以保存这次原始结果。

审计：没有读取 kope 目录/卡片/SQLite/历史经验库，没有调用 Kope-mem，没有记忆写入。只使用本 PASI-597 实验生成的运行缓存，没有提交/推送/PR，没有修改原始算子或候选，没有联系下一角色。未重试已知满配额附件。
