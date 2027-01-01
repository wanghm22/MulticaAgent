#!/usr/bin/env python3
"""Serial evaluation of complete manifests, with foreground bounded waits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
BASE = ROUND.parent/'baseline'
PREVIOUS = ROUND.parent/'round2/profile'
INCUMBENTS = json.loads((PREVIOUS/'winners.json').read_text())['winners']
ROOT = ROUND.parents[2]
OPS = ['abs','aminmax','conv2d','mm','mv','softmax','topk']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,path)


def gpu_idle(tag, deadline):
    while True:
        q = subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,process_name','--format=csv,noheader'],capture_output=True,text=True,timeout=40)
        (HERE/'logs'/(tag+'-gpu-processes.txt')).write_text(q.stdout+q.stderr)
        if q.returncode:
            raise RuntimeError('GPU process inspection failed: '+q.stderr)
        active = [l for l in q.stdout.splitlines() if 'GPU-833ea238-61de-fb95-99d0-ac9630763afd' in l]
        if not active:
            return
        if time.monotonic()>deadline:
            raise RuntimeError('Other GPU0 processes remained active: '+str(active))
        print('WAIT external GPU0 process',active,flush=True)
        time.sleep(30)


def measure(record, suffix='', ops=None):
    cid = record['candidate_id']
    safe = re.sub(r'[^a-zA-Z0-9_.-]','_',cid)+suffix
    out = HERE/'runs'/safe
    out.mkdir(parents=True,exist_ok=True)
    code = out/'input'
    code.mkdir(exist_ok=True)
    op = record['operator']
    source = Path(record['source'])
    actual = sha(source)
    if actual != record['sha256']:
        raise RuntimeError(f'SHA256 mismatch {cid}: {actual} != {record["sha256"]}')
    shutil.copy2(source,code/(op+'.py'))
    assert sha(code/(op+'.py')) == actual
    gpu_idle(safe,time.monotonic()+2400)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TRITON_CACHE_DIR=str(BASE/'cache/triton'))
    command=['taskset','-c','0-7','/usr/bin/python3','-u',str(HERE/'runner.py'),
             '--candidate-id',cid,'--candidate-code-dir',str(code),'--ops',op,
             '--suite-dir',str(BASE/'source'),'--data-dir',str(BASE/'data'),
             '--runtime-cache-dir',str(BASE/'cache/flaggems'),'--require-frozen-data',
             '--iteration','3','--known-smoke-failures',str(HERE/('reference-known-smoke-failures.json' if record.get('original_baseline_reference') else 'known-smoke-failures.json' if record.get('is_incumbent') else 'candidate-known-smoke-failures.json')),
             '--output-dir',str(out)]
    save(out/'command.json',dict(argv=command,env={k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','TRITON_CACHE_DIR']},cwd=str(ROOT)))
    with (HERE/'reproduce.sh').open('a') as f:
        f.write('CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRITON_CACHE_DIR='+shlex.quote(str(BASE/'cache/triton'))+' '+shlex.join(command)+'\n')
    began=time.monotonic()
    print('START',cid,flush=True)
    try:
        with (out/'console.log').open('w') as log:
            result=subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        payload=json.loads((out/'results.json').read_text())
        row=payload['candidates'][0]
        row.update(manifest_record=record,original_source=str(source),original_sha256=actual,
                   origin_orchestrator=record.get('origin_orchestrator'),
                   base_candidate_id=record.get('base_candidate_id'),
                   environment=payload['environment'],protocol=payload['protocol'],
                   command_file=str(out/'command.json'),console_log=str(out/'console.log'),
                   raw_log=str(out/'logs'/(op+'.log')),runner_exit_code=result.returncode)
        row['original_command']='python3 Operator/benchmark/'+op+'_benchmark.py (sections 0-4 used by frozen harness; long section 5 replaced as documented)'
        row['hardware_counters']=dict(status='unavailable',reason='ERR_NVGPUCTRPERM established by baseline',
            evidence=str(BASE/'logs/ncu.csv'),evidence_sha256=sha(BASE/'logs/ncu.csv'),
            unavailable=['cycles','instructions','IPC','L1/L2 cache misses and hit rates','DRAM bytes/bandwidth','SM/tensor utilization','achieved occupancy','load/store stalls','warp stalls'],
            reattempted=False)
        row['controller_wall_seconds']=time.monotonic()-began
        if sha(source)!=actual: raise RuntimeError('Original source changed during measurement')
        row['original_baseline_reference']=bool(record.get('original_baseline_reference'))
        if record.get('original_baseline_reference') and row.get('smoke',{}).get('existing_failures'):
            row['eligible']=False
            row['measurement_scope']='diagnostic_only_original_reference_legacy_api_failure'
            row['correctness']['classification']='target_correctness_passed_with_legacy_api_failure'
            row['selection_exclusion']='Original reference API defect; target diagnostic timing only; never replaces a repaired candidate.'
        print('DONE',cid,'eligible',row['eligible'],'median',row.get('measurements',{}).get('gpu_graph',{}).get('median'),flush=True)
        save(out/'record.json',row)
        return row
    except Exception as exc:
        row=dict(candidate_id=cid,operator=op,manifest_record=record,original_source=str(source),original_sha256=actual,
                 build=dict(status='failed_or_timed_out'),correctness=dict(status='not_verified'),eligible=False,
                 measurements={},error=dict(message=str(exc),traceback=traceback.format_exc()),console_log=str(out/'console.log'),command_file=str(out/'command.json'))
        save(out/'record.json',row)
        print('FAILED',cid,str(exc),flush=True)
        return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['incumbent','references','manifests','repeat'],required=True)
    args=parser.parse_args()
    with (HERE/'gpu-measurement.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.mode=='incumbent':
            # The previous list is provisional only; derive current legacy exceptions
            # from actual incumbent results, then require exact agreement before reuse.
            provisional=json.loads((HERE/'provisional-incumbent-known.json').read_text())
            save(HERE/'known-smoke-failures.json',provisional)
            records=[]
            for op in OPS:
                c=INCUMBENTS[op]
                records.append(measure(dict(candidate_id=c['candidate_id'],operator=op,source=c['source'],sha256=c['sha256'],
                    origin_orchestrator=c.get('origin_orchestrator'),base_candidate_id=c.get('base_candidate_id'),
                    is_incumbent=True,prior_selected_source=c['selected_source'])))
            actual={r['operator']:{c['name']:c['error'] for c in r.get('smoke',{}).get('cases',[]) if c['status']=='failed'} for r in records}
            assert actual==provisional, 'Current incumbent smoke differs from previous; inspect before using legacy exceptions'
            assert all(r.get('eligible') for r in records), 'Incumbent failed target or new smoke gate'
            save(HERE/'known-smoke-failures.json',actual)
            candidate_known={op:dict(v) for op,v in actual.items()}
            candidate_known['aminmax'].pop('small_out',None)
            save(HERE/'candidate-known-smoke-failures.json',candidate_known)
            save(HERE/'incumbent-smoke-observed.json',dict(iteration=3,observed=actual,source='actual fresh per-candidate incumbent subprocess checks',new_aminmax_small_out_waiver=False))
            return
        if args.mode=='references':
            refs=[]
            for op in OPS:
                source=BASE/'source/Operator/code'/(op+'.py')
                refs.append(dict(candidate_id='r0_baseline_'+op,operator=op,source=str(source),sha256=sha(source),origin_orchestrator=None,origin_note='r0 original baseline; no producing orchestrator',base_candidate_id=None,original_baseline_reference=True))
            save(HERE/'original-reference-input.json',refs)
            for record in refs:
                matching=next((c for c in INCUMBENTS.values() if c['candidate_id']==record['candidate_id'] and c['sha256']==record['sha256']),None)
                if matching:
                    print('DEDUP reference/incumbent',record['candidate_id'],flush=True)
                    continue
                measure(record)
            return
        if args.mode=='repeat':
            records=[json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*/record.json')) if not p.parent.name.endswith('_repeat')]
            selected=[]
            for op in OPS:
                rows=[r for r in records if r['operator']==op and r.get('eligible')]
                if not rows: continue
                fastest=min(rows,key=lambda r:r['measurements']['gpu_graph']['median'])
                fm=fastest['measurements']['gpu_graph']['median']
                for r in rows:
                    m=r['measurements']['gpu_graph']
                    if r['candidate_id']==INCUMBENTS[op]['candidate_id'] or r['manifest_record'].get('original_baseline_reference') or (op=='aminmax' and not r.get('smoke',{}).get('existing_failures')) or (m['median']-fm)/m['median']<=max(.02,2*m['cv'],2*fastest['measurements']['gpu_graph']['cv']):
                        selected.append(r)
            selected_ids={r['candidate_id'] for r in selected}
            selected += [r for r in records if r['manifest_record'].get('original_baseline_reference') and r.get('measurements',{}).get('gpu_graph') and r['candidate_id'] not in selected_ids]
            save(HERE/'repeat-plan.json',[r['candidate_id'] for r in selected])
            for r in selected: measure(r['manifest_record'],suffix='_repeat')
            return
        deadline=time.monotonic()+2400
        completed=set()
        while len(completed)<3:
            progress=False
            for i in range(3):
                if i in completed: continue
                manifest=ROUND/f'orch{i}/manifest.json'
                if not manifest.exists(): continue
                try: data=json.loads(manifest.read_text())
                except (OSError,json.JSONDecodeError): continue
                candidates=data['candidates']
                assert isinstance(candidates,list) and candidates, 'manifest candidates must be nonempty list'
                assert set(OPS)<=set(c['operator'] for c in candidates), 'Incomplete operator coverage'
                assert len({c['candidate_id'] for c in candidates})==len(candidates), 'duplicate candidate_id'
                for c in candidates:
                    src=c.get('source') or c.get('candidate_source') or c.get('code_path')
                    assert sha(src)==(c.get('sha256') or c.get('source_sha256')), 'source SHA mismatch'
                save(HERE/'manifests'/f'orch{i}.json',data)
                for c in candidates:
                    r=dict(c)
                    r['origin_orchestrator']=i
                    r['source']=r.get('source') or r.get('candidate_source') or r.get('code_path')
                    r['sha256']=r.get('sha256') or r.get('source_sha256')
                    if not r.get('source') or not r.get('sha256'): raise RuntimeError('Missing source/hash in manifest '+str(r))
                    r['base_candidate_id']=r.get('base_candidate_id') or INCUMBENTS[r['operator']]['candidate_id']
                    measure(r)
                assert set(OPS)<=set(c['operator'] for c in candidates), 'Incomplete operator coverage'
                completed.add(i)
                save(HERE/'manifest-progress.json',dict(completed=sorted(completed),deadline_remaining_s=deadline-time.monotonic()))
                progress=True
            if len(completed)==3: break
            if time.monotonic()>deadline:
                raise RuntimeError('40 minute manifest deadline; missing '+str(sorted(set(range(3))-completed)))
            if not progress:
                print('WAIT manifests',sorted(set(range(3))-completed),flush=True)
                time.sleep(30)


if __name__=='__main__':
    (HERE/'manifests').mkdir(exist_ok=True)
    main()
