#!/usr/bin/env python3
"""Run the published winners with frozen inputs and fresh compiler/runtime caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    experiment = Path(__file__).resolve().parent
    repository = experiment.parents[1]
    operators = ['abs', 'aminmax', 'conv2d', 'mm', 'mv', 'softmax', 'topk']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ops', nargs='+', choices=operators, default=operators)
    parser.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES value')
    parser.add_argument('--cpu-affinity', default='0-7', help='taskset CPU list')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path(tempfile.mkdtemp(prefix='pasi597-final-'))).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('--output-dir must be empty so caches and results are fresh')
    output.mkdir(parents=True, exist_ok=True)
    winners = json.loads((experiment/'round3/profile/winners.json').read_text())['winners']
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
               TRITON_CACHE_DIR=str(output/'cache/triton'))
    failures = []
    for operator in args.ops:
        source = repository/'Operator/code'/f'{operator}.py'
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != winners[operator]['sha256']:
            raise RuntimeError(f'{operator}: published source differs from the measured winner')
        command = ['taskset', '-c', args.cpu_affinity, sys.executable,
                   str(experiment/'round3/profile/runner.py'),
                   '--suite-dir', str(experiment/'baseline/source'),
                   '--candidate-code-dir', str(repository/'Operator/code'),
                   '--data-dir', str(experiment/'baseline/data'), '--require-frozen-data',
                   '--runtime-cache-dir', str(output/'cache/flaggems'),
                   '--output-dir', str(output/operator), '--ops', operator,
                   '--candidate-id', winners[operator]['candidate_id'], '--iteration', '3']
        print(f'Running {operator}; output: {output/operator}', flush=True)
        result = subprocess.run(command, env=env, cwd=repository)
        result_file = output/operator/'results.json'
        payload = json.loads(result_file.read_text()) if result_file.exists() else {}
        rows = payload.get('candidates', [])
        if result.returncode or len(rows) != 1 or not rows[0].get('eligible'):
            failures.append(operator)
    print(json.dumps({'output': str(output), 'failed': failures}, indent=2))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
