#!/usr/bin/env bash
# Profiler-only reproduction entry point. Not executed by Orchestrator.
# Run from the shared MulticaAgent repository root; use a fresh output directory.
set -euo pipefail
experiment="$PWD/Experiment/PASI-597"
baseline="$experiment/baseline"
candidates="$experiment/round2/orch0/candidates"
profile_output="${1:?Pass a fresh output directory for profiler results}"
for operator in abs aminmax conv2d mm mv softmax topk; do
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  TRITON_CACHE_DIR="$baseline/cache/triton" \
  taskset -c 0-7 /usr/bin/python3 -u "$experiment/round1/profile/runner.py" \
    --candidate-code-dir "$candidates" --ops "$operator" \
    --candidate-id-prefix r2_o0 --iteration 2 \
    --suite-dir "$baseline/source" --data-dir "$baseline/data" \
    --require-frozen-data --runtime-cache-dir "$baseline/cache/flaggems" \
    --seed 20270102 --warmup 20 --samples 50 --blocks 3 --graph-batch 100 \
    --output-dir "$profile_output/r2_o0_$operator"
done
