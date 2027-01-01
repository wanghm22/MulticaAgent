#!/usr/bin/env bash
# Profiler handoff only. The Orchestrator did not execute this GPU command.
set -euo pipefail
BASE='/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/baseline'
OUT='/home/root-h3c/multica_workspaces/pasiphae-zc-a8f3aac38151/pasi-597-cd618f90f484/workdir/MulticaAgent/Experiment/PASI-597/round1/orch2'
env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  TRITON_CACHE_DIR="$BASE/cache/triton" \
  taskset -c 0-7 /usr/bin/python3 -u "$BASE/runner.py" \
  --candidate-code-dir "$OUT/candidates" \
  --candidate-id-prefix r1_o2 --iteration 1 \
  --ops abs aminmax conv2d mm mv softmax topk \
  --suite-dir "$BASE/source" --data-dir "$BASE/data" \
  --require-frozen-data --runtime-cache-dir "$BASE/cache/flaggems" \
  --seed 20270102 --warmup 20 --samples 50 --blocks 3 --graph-batch 100 \
  --output-dir "$OUT/profiler-results"
