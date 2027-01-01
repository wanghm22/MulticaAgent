Seven CPU operators completed exactly three optimization rounds.

67 new candidates were measured; 4 failed correctness/build checks. All failed and slower candidates were excluded from selection; each next-round start was validated.

| Operator | Original median (µs) | Final median (µs) | Cross-round ratio | Selected source |
|---|---:|---:|---:|---|
| abs | 17.033 | 17.544 | 0.971× | baseline_abs |
| aminmax | 23.489 | 19.548 | 1.202× | r3_o1_aminmax_half_integer_keys |
| conv2d | 276.988 | 285.638 | 0.970× | baseline_conv2d |
| mm | 16.535 | 12.953 | 1.276× | r2_o0_mm_m4n64 |
| mv | 6.420 | 6.496 | 0.988× | baseline_mv |
| softmax | 81.711 | 83.928 | 0.974× | baseline_softmax |
| topk | 27.254 | 16.705 | 1.631× | r3_o1_topk_half_key_filter |

Timing ratios compare recorded medians from different rounds. Selection itself used each round's remeasured baseline under matching CPU settings; see selection-history.csv and individual Profiler reports for variability and confidence.

Hardware counters were unavailable on this host. Logical bandwidth and throughput are estimates from wall-clock measurements, not measured DRAM traffic or hardware utilization.

The supplied local CPU directory is triton_cpu (underscore). Flash attention is excluded.

Final complete source files are in Operator/code/triton_cpu/. The experiment records attached to Multica issue PASI-482 contain knowledge cards and a SQLite database that preserve round, parent version and source Orchestator; the database passed integrity and foreign-key checks.
