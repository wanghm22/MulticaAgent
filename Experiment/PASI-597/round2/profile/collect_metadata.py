#!/usr/bin/env python3
"""Collect untimed compiler metadata in isolated serial subprocesses."""
import fcntl
import json
import os
import subprocess
import time
from evaluate import HERE, BASE, ROOT, save


def main():
    records = [json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*/record.json'))
               if not p.parent.name.endswith('_repeat')]
    results = {}
    with (HERE/'gpu-measurement.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for row in records:
            cid = row['candidate_id']
            if not row.get('eligible'):
                results[cid] = dict(status='not_collected', reason='Correctness/build gate failed; kernel not rerun')
                continue
            out = HERE/'target-metadata'/cid
            out.mkdir(parents=True, exist_ok=True)
            command = ['taskset', '-c', '0-7', '/usr/bin/python3', '-u',
                       str(HERE/'compiler_metadata.py'), '--candidate-id', cid]
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
                       TRITON_CACHE_DIR=str(BASE/'cache/triton'))
            save(out/'command.json', dict(argv=command, cwd=str(ROOT),
                 env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','TRITON_CACHE_DIR']}))
            try:
                with (out/'console.log').open('w') as log:
                    proc = subprocess.run(command, env=env, cwd=ROOT, stdout=log,
                                          stderr=subprocess.STDOUT, timeout=600)
                results[cid] = json.loads((out/'metadata.json').read_text())
                results[cid]['collector_exit_code'] = proc.returncode
            except Exception as exc:
                results[cid] = dict(status='unavailable', error=str(exc), log=str(out/'console.log'))
            print(cid, results[cid]['status'], flush=True)
            save(HERE/'target-compiler-metadata.json', results)
        save(HERE/'target-compiler-metadata.json', results)


if __name__ == '__main__':
    main()
