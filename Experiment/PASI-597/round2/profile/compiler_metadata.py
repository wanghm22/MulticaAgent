#!/usr/bin/env python3
"""Read runtime/compiler launch metadata in a separate untimed target-only pass."""
import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import traceback
from evaluate import HERE, BASE, ROOT, OPS, save, sha, gpu_idle
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--candidate-id',required=True)
    options=parser.parse_args()
    gpu_idle('compiler-metadata',time.monotonic()+2400)
    os.environ['FLAGGEMS_CACHE_DIR']=str(BASE/'cache/flaggems')
    os.environ['TRITON_CACHE_DIR']=str(BASE/'cache/triton')
    os.environ.pop('FLAGGEMS_DB_URL',None)
    spec=importlib.util.spec_from_file_location('p597_frozen_harness',BASE/'runner.py')
    harness=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    import torch
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    rows=[json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*/record.json')) if not p.parent.name.endswith('_repeat')]
    rows=[r for r in rows if r['candidate_id']==options.candidate_id and r.get('eligible')]
    results={}
    for row in rows:
        cid,op=row['candidate_id'],row['operator']
        out=HERE/'target-metadata'/cid
        out.mkdir(parents=True,exist_ok=True)
        try:
            args=argparse.Namespace(suite_dir=BASE/'source',candidate_code_dir=Path(row['candidate_source']).parent)
            bench,code,_,_=harness.prepare(op,args,out)
            assert sha(code)==row['original_sha256']
            text=bench.read_text()
            setup=text.split('# ========== 3.',1)[0]
            g={'__file__':str(bench),'__name__':'__main__'}
            with (out/'log.txt').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                random.seed(20270102)
                torch.manual_seed(20270102)
                torch.cuda.manual_seed_all(20270102)
                harness.exec_segment(setup,0,bench,g)
                frozen=torch.load(BASE/'data'/(op+'.pt'),map_location='cpu',weights_only=True)
                for name in harness.INPUTS[op]: g[name]=frozen[name].to('cuda')
                result=harness.call_for(op,g)()
                torch.cuda.synchronize()
                compiled=harness.launch_metadata(g)
                module=g[{'conv2d':'conv_module'}.get(op,op+'_module')]
                seen=set()
                def inspect_object(name,obj):
                    if id(obj) in seen: return
                    seen.add(id(obj))
                    caches=getattr(obj,'device_caches',None)
                    if isinstance(caches,dict):
                        for device,entry in caches.items():
                            if not isinstance(entry,tuple) or not entry or not isinstance(entry[0],dict): continue
                            for key,kernel in entry[0].items():
                                meta=getattr(kernel,'metadata',None)
                                if meta is None: continue
                                compiled.append(dict(symbol=name,device=device,kernel_name=getattr(kernel,'name',None),
                                    compiler_metadata={k:harness.json_value(v) for k,v in meta._asdict().items()} if hasattr(meta,'_asdict') else str(meta),
                                    registers_per_thread=getattr(kernel,'n_regs',None),spills=getattr(kernel,'n_spills',None),
                                    provenance='in-process JIT device cache after one exact target call; compiler/launcher data, not hardware counters'))
                    nested=getattr(obj,'fn',None)
                    if nested is not None and nested is not obj and not isinstance(nested,type(sys)):
                        inspect_object(name+'.fn',nested)
                for name,obj in vars(module).items():
                    if not name.startswith('__') and callable(obj): inspect_object(name,obj)
            results[cid]=dict(status='collected' if compiled else 'not_exposed',source=row['original_source'],sha256=row['original_sha256'],
                input='same frozen baseline target',calls=1,timed=False,metadata=compiled,log=str(out/'log.txt'),
                limitation='Compiler registers/shared/spills/static configuration only. Native/pointwise-generated kernels may not expose metadata. No occupancy/utilization/traffic/stall hardware counters.')
            print(cid,len(compiled),'metadata entries',flush=True)
        except Exception as exc:
            results[cid]=dict(status='unavailable',error=str(exc),traceback=traceback.format_exc())
            traceback.print_exc()
        save(HERE/'target-metadata'/cid/'metadata.json',results[cid])


if __name__=='__main__': main()
