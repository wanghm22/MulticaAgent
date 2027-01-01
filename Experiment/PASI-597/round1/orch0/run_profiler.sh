#!/usr/bin/env bash
set -euo pipefail
# Profiler-only entrypoint. Not executed by Orchestrator.
ORCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd -- "$ORCH_DIR/../../baseline" && pwd)"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export TRITON_CACHE_DIR="$ORCH_DIR/profiler_cache/triton"
exec taskset -c 0-7 /usr/bin/python3 -u "$BASE_DIR/runner.py" --candidate-code-dir "$ORCH_DIR/candidates" --candidate-id-prefix r1_o0 --iteration 1 --suite-dir "$BASE_DIR/source" --data-dir "$BASE_DIR/data" --runtime-cache-dir "$BASE_DIR/cache/flaggems" --require-frozen-data --output-dir "$ORCH_DIR/profiler_results" "$@"
