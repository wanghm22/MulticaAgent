#!/usr/bin/env python3
"""Frozen original benchmark correctness + isolated, reusable CUDA measurements.

Never edits a candidate. Each run copies code into output/isolated/<op>/Operator.
Use --data-dir BASELINE/data for identical tensors in every subsequent round.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import sys
import time
import traceback
from smoke_checks import run_checks

OPS = ['abs', 'aminmax', 'conv2d', 'mm', 'mv', 'softmax', 'topk']
INPUTS = {'abs': ['inp'], 'aminmax': ['x'], 'conv2d': ['x', 'weight', 'bias'],
          'mm': ['a', 'b'], 'mv': ['mat', 'vec'], 'softmax': ['x'], 'topk': ['x']}
BYTES = {'abs': 8388608, 'aminmax': 2113536, 'conv2d': 598144,
         'mm': 363200, 'mv': 330048, 'softmax': 4194304, 'topk': 2097152}
WORK = {'abs': 1048576, 'aminmax': 2097152, 'conv2d': 150994944,
        'mm': 4915200, 'mv': 327680, 'softmax': 4194304, 'topk': None}
WORK_KIND = {'abs': 'elementwise abs operations (not IEEE arithmetic FLOPs)',
             'aminmax': 'min/max comparisons (benchmark estimate, not arithmetic FLOPs)',
             'conv2d': 'arithmetic FLOPs, FMA=2, excludes bias addition',
             'mm': 'arithmetic FLOPs, FMA=2', 'mv': 'arithmetic FLOPs, FMA=2',
             'softmax': 'benchmark rough operation estimate; exp counted as one; not IEEE FLOPs',
             'topk': 'unavailable: implementation-dependent comparisons'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def stats(values):
    v = sorted(values)
    q = (len(v) - 1) * .95
    lo = int(q)
    p95 = v[lo] + (v[min(lo + 1, len(v)-1)] - v[lo]) * (q-lo)
    mean = statistics.mean(v)
    sd = statistics.stdev(v) if len(v) > 1 else 0
    return dict(n=len(v), unit='us/call', mean=mean, median=statistics.median(v),
                min=v[0], p95=p95, std_sample=sd, cv=sd/mean, raw_samples=values)


def call_for(op, g):
    f = g['my_' + op]
    if op == 'abs': return lambda: f(g['inp'])
    if op == 'aminmax': return lambda: f(g['x'], dim=g['dim'], keepdim=g['keepdim'])
    if op == 'conv2d': return lambda: f(g['x'], g['weight'], g['bias'], g['strides'],
                                      g['padding_2'], g['dilations'], g['groups'])
    if op == 'mm': return lambda: f(g['a'], g['b'])
    if op == 'mv': return lambda: f(g['mat'], g['vec'])
    if op == 'softmax': return lambda: f(g['x'], g['dim'])
    if op == 'topk': return lambda: f(g['x'], g['k'], g['dim'], g['largest'], g['sorted_flag'])
    raise ValueError(op)


def json_value(x):
    if isinstance(x, (str, int, bool)) or x is None: return x
    if isinstance(x, float):
        import math
        return x if math.isfinite(x) else str(x)
    if isinstance(x, (list, tuple)): return [json_value(y) for y in x]
    return str(x)


def exec_segment(segment, line_offset, path, g):
    exec(compile('\n' * line_offset + segment, str(path), 'exec'), g)


def launch_metadata(g):
    """Read in-process compiled kernels, never a historical tuning database."""
    records = []
    for module_name, module in g.items():
        if not module_name.endswith('_module') or not hasattr(module, '__dict__'):
            continue
        for name, obj in vars(module).items():
            caches = getattr(obj, 'kernel_cache', None)
            if not isinstance(caches, tuple) or not caches:
                continue
            for entry in caches[0].values():
                kernel, constexprs = entry[:2]
                meta = getattr(kernel, 'metadata', None)
                row = dict(symbol=name, kernel_name=getattr(kernel, 'name', None),
                    constexprs={k: json_value(v) for k, v in constexprs.items()},
                    compiler_metadata={k: json_value(v) for k,v in meta._asdict().items()} if hasattr(meta, '_asdict') else str(meta),
                    registers_per_thread=getattr(kernel, 'n_regs', None),
                    spills=getattr(kernel, 'n_spills', None),
                    provenance='compiler/launcher metadata, not hardware counters')
                records.append(row)
    return records


def prepare(op, args, out):
    bench = args.suite_dir / 'Operator' / 'benchmark' / (op + '_benchmark.py')
    code = args.candidate_code_dir / (op + '.py')
    isolated = out / 'isolated' / op / 'Operator'
    (isolated / 'code').mkdir(parents=True, exist_ok=True)
    (isolated / 'benchmark').mkdir(parents=True, exist_ok=True)
    ccopy, bcopy = isolated / 'code' / code.name, isolated / 'benchmark' / bench.name
    shutil.copy2(code, ccopy)
    shutil.copy2(bench, bcopy)
    return bcopy, ccopy, bench, code


def run_op(op, args, out, torch):
    began = time.perf_counter()
    bench, code, original_bench, original_code = prepare(op, args, out)
    result = dict(candidate_id=(args.candidate_id or f'{args.candidate_id_prefix}_{op}'), operator=op,
                  iteration=args.iteration, build={'status': 'not_run'},
                  correctness={'status': 'not_run'}, measurements={},
                  candidate_source=str(original_code), isolated_source=str(code),
                  source_sha256=sha(code), benchmark_source=str(original_bench),
                  benchmark_sha256=sha(bench), eligible=False,
                  hardware_counters={'status': 'not_collected'},
                  logical_bytes_per_call=BYTES[op], work_per_call=WORK[op],
                  work_kind=WORK_KIND[op], command=' '.join(sys.argv))
    text = bench.read_text()
    # Exact unchanged original setup, then exact unchanged warmup/correctness.
    wmark, pmark = '# ========== 3.', '# ========== 5.'
    setup, tail = text.split(wmark, 1)
    check = wmark + tail.split(pmark, 1)[0]
    g = {'__file__': str(bench), '__name__': '__main__'}
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    try:
        exec_segment(setup, 0, bench, g)
        if g.get('device') != 'cuda':
            raise RuntimeError('GPU required; CPU fallback is forbidden')
        result['build']['status'] = 'import_passed'
        data_path = args.data_dir / (op + '.pt')
        if data_path.exists():
            tensors = torch.load(data_path, map_location='cpu', weights_only=True)
            for name in INPUTS[op]:
                if tuple(g[name].shape) != tuple(tensors[name].shape) or g[name].dtype != tensors[name].dtype:
                    raise RuntimeError('Frozen input contract mismatch: ' + name)
                g[name] = tensors[name].to('cuda')
            mode = 'loaded_frozen_tensors'
        else:
            if args.require_frozen_data:
                raise FileNotFoundError(data_path)
            args.data_dir.mkdir(parents=True, exist_ok=True)
            torch.save({name: g[name].cpu() for name in INPUTS[op]}, data_path)
            mode = 'seeded_original_benchmark_tensors_saved'
        result['data'] = dict(path=str(data_path), sha256=sha(data_path), mode=mode,
                              seed=args.seed, tensors={})
        for name in INPUTS[op]:
            tensor = g[name]
            raw_hash = hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()
            result['data']['tensors'][name] = dict(shape=list(tensor.shape),
                dtype=str(tensor.dtype), stride=list(tensor.stride()), device=str(tensor.device),
                numel=tensor.numel(), bytes=tensor.numel()*tensor.element_size(), sha256=raw_hash)
        result['attributes'] = {key: json_value(g[key]) for key in
            ['dim', 'keepdim', 'strides', 'padding_2', 'dilations', 'groups', 'k', 'largest', 'sorted_flag'] if key in g}
        try:
            exec_segment(check, setup.count('\n'), bench, g)
            result['correctness']['status'] = 'passed'
            result['build']['status'] = 'passed_warmup_and_launch'
            result['original_warmup_calls'] = 5
        except AssertionError as exc:
            result['correctness'] = dict(status='failed', error=str(exc), traceback=traceback.format_exc())
            result['build']['status'] = 'passed_warmup_and_launch'
            result['original_warmup_calls'] = 5
            traceback.print_exc()
        result['correctness']['original_assertions_unchanged'] = True
        result['correctness']['metrics'] = {key: json_value(g[key]) for key in
            ['max_abs_err', 'max_rel_err', 'min_abs_err', 'min_rel_err', 'violations',
             'total', 'atol', 'rtol', 'sum_err', 'gather_err', 'set_err'] if key in g}
        result['smoke'] = run_checks(op, g, torch)
        known = json.loads(args.known_smoke_failures.read_text()).get(op, {}) if args.known_smoke_failures else {}
        failures = [c for c in result['smoke']['cases'] if c['status'] == 'failed']
        result['smoke']['existing_failures'] = [c['name'] for c in failures if known.get(c['name']) == c.get('error')]
        result['smoke']['new_failures'] = [c['name'] for c in failures if known.get(c['name']) != c.get('error')]
        result['smoke']['regression_status'] = 'failed' if result['smoke']['new_failures'] else 'passed'
        if result['correctness']['status'] != 'passed' or result['smoke']['regression_status'] != 'passed':
            result['eligible'] = False
            result['measurement_scope'] = 'not_measured_correctness_gate_failed'
            return result
        fn = call_for(op, g)
        for _ in range(args.warmup): out_tensor = fn()
        torch.cuda.synchronize()
        result['additional_warmup_calls'] = args.warmup
        result['measurement_scope'] = ('eligible' if result['correctness']['status'] == 'passed'
                                       else 'diagnostic_only_correctness_failed')
        if args.profile:
            torch.cuda.nvtx.range_push('profile_' + op)
            out_tensor = fn()
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            result['profile_range'] = 'profile_' + op
            result['eligible'] = result['correctness']['status'] == 'passed' and result['smoke']['regression_status'] == 'passed'
            return result
        graph = torch.cuda.CUDAGraph()
        # All candidate host logic remains unchanged; CPU dispatch is outside graph replay timing.
        with torch.cuda.graph(graph):
            for _ in range(args.graph_batch): graph_output = fn()
        for _ in range(5): graph.replay()
        torch.cuda.synchronize()
        # Graph must reproduce the eager output for these same tensors.
        eager_output = fn()
        torch.cuda.synchronize()
        eager_list = eager_output if isinstance(eager_output, (tuple, list)) else [eager_output]
        graph_list = graph_output if isinstance(graph_output, (tuple, list)) else [graph_output]
        graph_same = len(eager_list) == len(graph_list) and all(torch.equal(a, b) for a,b in zip(eager_list, graph_list))
        result['graph_output_equals_eager'] = graph_same
        if not graph_same: raise RuntimeError('CUDA graph output differs from eager; primary metric unavailable')
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); end.record(); end.synchronize()  # event initialization excluded
        gpu, eager_gpu, wall, blocks = [], [], [], []
        for block in range(args.blocks):
            bgpu, beager, bwall = [], [], []
            for _ in range(args.samples):
                torch.cuda.synchronize()
                start.record(); graph.replay(); end.record(); end.synchronize()
                bgpu.append(start.elapsed_time(end) * 1000 / args.graph_batch)
            for _ in range(args.samples):
                torch.cuda.synchronize()
                start.record(); out_tensor = fn(); end.record(); end.synchronize()
                beager.append(start.elapsed_time(end) * 1000)
            for _ in range(args.samples):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                out_tensor = fn()
                torch.cuda.synchronize()
                bwall.append((time.perf_counter_ns() - t0) / 1000)
            gpu += bgpu; eager_gpu += beager; wall += bwall
            blocks.append(dict(block=block, gpu_graph=stats(bgpu), eager_gpu=stats(beager), e2e=stats(bwall)))
        result['measurements'] = dict(gpu_graph=stats(gpu), eager_gpu=stats(eager_gpu),
                                      e2e=stats(wall), blocks=blocks,
                                      graph_batch=args.graph_batch, graph_warmup_replays=5)
        med = result['measurements']['gpu_graph']['median']
        result['derived'] = dict(logical_effective_GB_s=BYTES[op]/(med*1e3),
            work_Top_s=None if WORK[op] is None else WORK[op]/(med*1e6),
            arithmetic_intensity=None if WORK[op] is None else WORK[op]/BYTES[op],
            elements_per_second=g[INPUTS[op][0]].numel()/(med*1e-6),
            label='logical bytes / graph median; NOT measured DRAM bandwidth; hot repeated data')
        result['eligible'] = result['correctness']['status'] == 'passed' and result['smoke']['regression_status'] == 'passed'
    except Exception as exc:
        result['error'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        if result['build']['status'] in ['not_run', 'import_passed']:
            result['build']['status'] = 'failed'
        result['eligible'] = False
    finally:
        result['launch_metadata'] = launch_metadata(g)
        result['total_operator_wall_seconds'] = time.perf_counter() - began
        print('RESULT', op, result['build']['status'], result['correctness']['status'], result.get('derived', {}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('--suite-dir', type=Path, default=here/'source')
    parser.add_argument('--candidate-code-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=here)
    parser.add_argument('--data-dir', type=Path, default=here/'data')
    parser.add_argument('--runtime-cache-dir', type=Path, default=here/'cache'/'flaggems',
                        help='Only a cache newly created within this experiment; reuse it across rounds to avoid retuning baseline')
    parser.add_argument('--require-frozen-data', action='store_true')
    parser.add_argument('--ops', nargs='+', choices=OPS, default=OPS)
    parser.add_argument('--candidate-id')
    parser.add_argument('--known-smoke-failures', type=Path)
    parser.add_argument('--candidate-id-prefix', default='r0_baseline')
    parser.add_argument('--iteration', type=int, default=0)
    parser.add_argument('--seed', type=int, default=20270102)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--samples', type=int, default=50)
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--graph-batch', type=int, default=100)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    if args.candidate_code_dir is None: args.candidate_code_dir = args.suite_dir/'Operator'/'code'
    out = args.output_dir.resolve()
    (out/'logs').mkdir(parents=True, exist_ok=True)
    # A no-memory experiment must not consult the user's prior autotuner cache.
    # These are new runtime-generated caches, scoped to this run's output.
    os.environ['FLAGGEMS_CACHE_DIR'] = str(args.runtime_cache_dir.resolve())
    os.environ.pop('FLAGGEMS_DB_URL', None)
    os.environ.setdefault('TRITON_CACHE_DIR', str(out/'cache'/'triton'))
    began = time.perf_counter()
    import torch
    import triton
    import flag_gems
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; CPU fallback forbidden')
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    environment = dict(timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        platform=platform.platform(), python=sys.version, python_executable=sys.executable,
        torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__,
        flag_gems=importlib.metadata.version('flag-gems'), numpy=importlib.metadata.version('numpy'),
        gpu=str(prop), gpu_name=prop.name, gpu_total_memory_bytes=prop.total_memory,
        gpu_sm_count=prop.multi_processor_count, compute_capability=list(torch.cuda.get_device_capability()),
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_cpu_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
        omp_num_threads=os.getenv('OMP_NUM_THREADS'), mkl_num_threads=os.getenv('MKL_NUM_THREADS'),
        triton_cache_dir=os.getenv('TRITON_CACHE_DIR'),
        flaggems_cache_dir=os.getenv('FLAGGEMS_CACHE_DIR'), flaggems_db_url=None,
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark)
    payload = dict(status='ok', iteration=args.iteration, environment=environment,
        protocol=dict(seed=args.seed, warmup_original=5, warmup_extra=args.warmup,
          blocks=args.blocks, samples_per_block=args.samples, graph_batch=args.graph_batch,
          primary_metric='measurements.gpu_graph.median (us/call), lower is better',
          validity='original benchmark assertions must pass; failed candidates are never winners',
          cache='hot repeated fixed inputs; no flush; graph allocator output addresses replayed',
          confidence='single candidate per operator: no comparative confidence; report CV/block medians',
          tie_rule='For later rounds, relative median gap <= max(2%, 2*max(CV)) => tie/low confidence; compare block medians too',
          original_benchmark_difference='Unchanged setup and correctness sections; fixed seeds and frozen input restore before warmup; CPU reference restricted to 8 threads. Section 5 (30s sleep/60s Python loop) replaced by CUDA graph events, eager events and synchronized per-call wall time. Section 6 formulas recorded explicitly; no precision relaxation.'),
        command=' '.join(sys.argv), candidates=[], winner_candidate_id={}, judge_input={})
    for op in args.ops:
        with (out/'logs'/(op+'.log')).open('w', buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                row = run_op(op, args, out, torch)
        payload['candidates'].append(row)
        payload['winner_candidate_id'][op] = row['candidate_id'] if row['eligible'] else None
        payload['judge_input'][op] = dict(candidate_id=row['candidate_id'], eligible=row['eligible'],
            correctness=row['correctness'], measurements=row['measurements'], derived=row.get('derived'),
            hardware_counters=row['hardware_counters'], logical_bytes_per_call=BYTES[op], work_per_call=WORK[op],
            work_kind=WORK_KIND[op], sampling_conditions=payload['protocol'])
        payload['total_wall_seconds'] = time.perf_counter()-began
        write_json(out/'results.json', payload)
        print(op, row['build']['status'], row['correctness']['status'],
              'graph median us', row['measurements'].get('gpu_graph', {}).get('median'), flush=True)
    print('Results:', out/'results.json', flush=True)


if __name__ == '__main__':
    main()
