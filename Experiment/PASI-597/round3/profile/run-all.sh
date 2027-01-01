#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode incumbent
python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode references
python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode manifests
python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode repeat
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 taskset -c 0-7 /usr/bin/python3 -u Experiment/PASI-597/round3/profile/collect_metadata.py
python3 Experiment/PASI-597/round3/profile/finalize.py
