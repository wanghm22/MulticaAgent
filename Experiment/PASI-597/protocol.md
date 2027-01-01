PASI-597: GPU kernel optimization without Kope-mem
=================================================

User scope: seven operators (`abs`, `aminmax`, `conv2d`, `mm`, `mv`,
`softmax`, `topk`), three optimization rounds. Flash attention is excluded.
No Kope-mem agent, knowledge cards, historical database or kope directory is
used. Files here are experiment results and current-round handoffs only.

Pipeline: baseline Profiler → Judge → Analyze → three concurrent
Orchestator agents → Profiler testing every delivered candidate. Repeat
analysis/implementation/measurement until round 3 completes. Each operator
has its own winning candidate; the next round must start from that exact
source. Judge insufficient_data is passed to Analyze for direct code analysis
with explicit uncertainty; it is never a reason to block the pipeline.

Correctness is a prerequisite for ranking. Preserve benchmark input, reference
and tolerances, along with public interfaces and documented semantics. Keep
original source and benchmarks immutable during candidate evaluation. Test
candidates in isolation and include the incumbent in each round. Record
candidate ID, operator, round, source hash, plan, and originating Orchestator.
Include failed candidates in the report. Do not claim an improvement if the
comparison is unavailable, incorrect, or within measurement noise.

Use one fixed GPU measurement environment and a repeatable test harness.
Remove idle perf attachment waits only in the isolated runner. Record timing
method, warmups, samples, distribution, seeds, compiler/runtime versions, and
hardware metrics or their unavailability. Distinguish measured counters from
derived throughput. Avoid simultaneous profiling and competing GPU workloads.

Conductor monitors task state through the Multica CLI and records snapshots
in activity.jsonl. A stopped worker with unfinished authorized work is
investigated and restarted as appropriate; duplicates are avoided when a run
is already queued or running. All required results are collected in this
foreground coordination turn before the final handoff.

Initial source revision: 481e7c1 (repository main at checkout).
Initial environment probe: two NVIDIA A100 80GB PCIe, driver 575.57.08,
CUDA driver capability 12.9. Profiler records actual execution device and
runtime versions.

Delivery constraint discovered during baseline/Judge handoff: Multica CLI's
generic permission error for attachments was a storage quota error. Judge's
CLI debug response identified `storage_limit_reached` from `/api/upload-file`,
with 999,999,647 / 1,000,000,000 bytes used. Plain issue comments work. Do not
repeat uploads, delete existing files or change the plan. Final source and
reports will be delivered through the authorized repository/PR and linked in
the single parent result comment; local paths alone are not file delivery.

Before rounds 2 and 3, the aminmax legacy out-shape failure is included as a
compatibility repair target. Noise ties preserve the incumbent when the
correctness behavior is equivalent. A candidate that fixes a demonstrated
interface defect without adding regressions may instead win a performance
tie; report this as a correctness improvement, not a measured speedup. Once a
winner fixes a legacy issue, recurrence is a new regression in later rounds.
