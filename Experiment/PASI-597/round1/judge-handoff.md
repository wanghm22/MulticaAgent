Conductor handoff of Judge's available output (round 1)
======================================================

Judge task: PASI-599, run 01a2d316-1f70-76cb-9b6a-d659933bf6d2.
This handoff records the Judge's public progress output while its final
structured report is being written. It does not mark that report completed.

Judge has confirmed all seven baseline sources, benchmark references, frozen
input hashes and winner references agree. Its announced determination for all
seven is `insufficient_data`; numerical conclusions are to remain separate
from low-confidence hypotheses. Nsight Compute counters are unavailable due
to the recorded `ERR_NVGPUCTRPERM` error. No counter or measured bottleneck is
invented here.

Available Judge hypotheses: current launch grids for mm, mv and softmax have
fewer CTAs than the 108 GPU SMs, which is a utilization hypothesis to validate,
not a measured utilization result. Actual topk path is torch.topk and actual
softmax path is inner_two_pass. Logical-byte throughput must not be mistaken
for measured DRAM bandwidth.

Analyze should proceed now under the user's explicit instruction to inspect
source directly when Judge cannot identify a bottleneck. Read the full final
judge/report.md and judge/judgements.json if already available, otherwise use
this handoff together with baseline/report.md and baseline/results.json.
The complete baseline, sources and correctness conditions are available.
Do not wait for additional hardware measurements.
