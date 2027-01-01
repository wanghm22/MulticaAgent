#!/usr/bin/env python3
"""Attach real profiling availability and render the baseline report from raw JSON."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
data = json.loads((BASE/'results.json').read_text())
repeat = json.loads((BASE/'repeat-validation/results.json').read_text())
metrics = ['gpu_cycles', 'gpu_instructions', 'gpu_IPC', 'L1_cache_misses',
           'L2_cache_misses', 'L1_hit_rate', 'L2_hit_rate', 'dram_read_bytes',
           'dram_write_bytes', 'dram_bandwidth_GB_s', 'SM_utilization_pct',
           'tensor_pipe_utilization_pct', 'achieved_occupancy_pct',
           'load_store_stall_pct', 'warp_stall_long_scoreboard_pct']
hardware = dict(status='unavailable', tool='Nsight Compute 2024.3.0', exit_code=1,
    error='ERR_NVGPUCTRPERM', driver_setting='RmProfilingAdminOnly: 1',
    evidence=['logs/ncu.csv', 'logs/ncu-console.log', 'logs/ncu-permission.txt'],
    scope='Device 0 performance-counter permission denied; applies to all seven operators',
    clock_control='none', cache_control='none', measured_metrics={k:None for k in metrics},
    note='No hardware counter values were collected; compiler metadata and logical bytes are separately labelled.')
assert data['iteration'] == 0 and len(data['candidates']) == 7
assert all(c['correctness']['status']=='passed' and c['eligible'] for c in data['candidates'])
assert 'ERR_NVGPUCTRPERM' in (BASE/'logs/ncu.csv').read_text()
data['hardware_profiling'] = hardware
data['source_commit'] = (BASE/'source_commit.txt').read_text().strip()
data['runner_sha256'] = hashlib.sha256((BASE/'runner.py').read_bytes()).hexdigest()
data['environment'].update(driver_version='575.57.08', host_cuda_toolkit='12.9',
    gpu_uuid='GPU-833ea238-61de-fb95-99d0-ac9630763afd', gpu_pci_bus_id='00000000:21:00.0',
    CPU='2 x AMD EPYC 9654 96-Core', gpu_l2_bytes=41943040,
    gpu_clock_policy='No clocks changed by profiler; application graphics/SM 1410 MHz, memory 1512 MHz in nvidia-smi snapshot',
    gpu_memory_note='nvidia-smi physical total 81920 MiB; torch usable total 81152 MiB')
data['protocol']['runtime_cache_policy'] = 'New experiment-local FlagGems cache; repeat/future rounds reuse only this experiment-generated cache. FLAGGEMS_DB_URL removed. Preliminary default-cache timings excluded.'
data['protocol']['ncu_run_separate_from_latency'] = True
data['benchmark_source'] = 'Unchanged source/Operator/benchmark/{operator}_benchmark.py, sections 0-4 executed; section 5 replaced as documented'
data['actual_shell_command'] = 'CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRITON_CACHE_DIR="$PWD/Experiment/PASI-597/baseline/cache/triton" taskset -c 0-7 python3 -u Experiment/PASI-597/baseline/runner.py --require-frozen-data > Experiment/PASI-597/baseline/logs/runner-console.log 2>&1'
repro = []
for row, old in zip(data['candidates'],repeat['candidates']):
    op=row['operator']
    assert op==old['operator']
    assert row['data']['sha256']==old['data']['sha256']
    assert row['data']['tensors']==old['data']['tensors']
    assert row['source_sha256']==old['source_sha256']
    assert row['launch_metadata']==old['launch_metadata']
    for group, filename in [('code',op+'.py'),('benchmark',op+'_benchmark.py'),('intro',op+'.md')]:
        origin=ROOT/'Operator'/group/filename
        snap=BASE/'source/Operator'/group/filename
        assert origin.read_bytes()==snap.read_bytes(), origin
    delta=(row['measurements']['gpu_graph']['median']/old['measurements']['gpu_graph']['median']-1)*100
    row['hardware_counters']=hardware
    row['original_full_benchmark_command']=f'python3 Operator/benchmark/{op}_benchmark.py'
    row['original_full_benchmark_executed']=False
    row['actual_evaluation_command']=data['actual_shell_command']
    row['selection']=dict(winner_candidate_id=row['candidate_id'],
        reason='Only baseline candidate for this operator; original correctness passed',
        relative_baseline_improvement_pct=0.0, relative_runner_up_improvement_pct=None,
        comparative_confidence='not_applicable_single_candidate',
        sampling_confidence='Stable same-input/same-config independent repeat; see exact CV and median delta')
    row['repeat_validation']=dict(source='repeat-validation/results.json',
        data_identical=True, launch_metadata_identical=True, correctness=old['correctness']['status'],
        gpu_graph_median_us=old['measurements']['gpu_graph']['median'],
        formal_vs_repeat_median_delta_pct=delta, samples=old['measurements']['gpu_graph']['n'])
    row['artifacts']=dict(full_code=f'source/Operator/code/{op}.py',
        benchmark=f'source/Operator/benchmark/{op}_benchmark.py',raw_log=f'logs/{op}.log',
        input=f'data/{op}.pt',source_sha256=row['source_sha256'])
    data['judge_input'][op].update(hardware_counters=hardware, launch_metadata=row['launch_metadata'],
        input=row['data'], repeat_validation=row['repeat_validation'], selection=row['selection'])
    repro.append(abs(delta))
data['validation']=dict(formal_process_exit_code=0, independent_repeat_process_exit_code=0,
    data_byte_identity=True, candidate_byte_identity=True, original_benchmark_byte_identity=True,
    original_intro_byte_identity=True, selected_launch_metadata_identity=True,
    max_absolute_repeat_median_delta_pct=max(repro),
    original_code_and_benchmark_git_diff='empty',
    preliminary_results='Excluded; preliminary/ used default library autotuning cache before isolation was corrected')
data['artifacts']=dict(report='report.md',results='results.json',harness='runner.py',
    reproduction='README.md',full_sources='source/Operator',frozen_inputs='data',logs='logs',
    experiment_generated_runtime_cache='cache/flaggems',archive='../baseline-artifacts.tar.gz')
(BASE/'results.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

lines=['status: **ok**', '', 'iteration: **0**。七个候选均构建/启动成功，并通过原 benchmark 的全部精度断言；每个算子只有一个 baseline，不进行跨算子的胜负比较。', '',
       'benchmark_source: `source/Operator/benchmark/{op}_benchmark.py`，原始第 0–4 节直接执行；未执行第 5 节的 30 秒等待/60 秒循环。精度条件保持原样，详见 `README.md`。', '',
       f'源码提交：`{data["source_commit"]}`。原代码、benchmark、intro 与快照逐字节一致，工作树原代码/benchmark diff 为空。', '',
       '## environment', '',
       f'采集 UTC：`{data["environment"]["timestamp_utc"]}`。GPU0 `NVIDIA A100 80GB PCIe`，UUID `GPU-833ea238-61de-fb95-99d0-ac9630763afd`，SM80 / 108 SM / 40 MiB L2；双卡主机仅使用 GPU0。driver 575.57.08，主机 CUDA 12.9，torch runtime CUDA 12.6。', '',
       'Python 3.10.12 / torch 2.14.1+cu126 / Triton 3.8.0 / FlagGems 5.5.0 / NumPy 2.2.6。没有安装或升级依赖。CPU 为双 AMD EPYC 9654；`taskset -c 0-7`，OMP/MKL/torch 8 线程，interop 1。完整版本与硬件快照位于 `logs/pip-freeze.txt`、`logs/lscpu.txt`、`logs/nvidia-smi-before.txt` / `logs/nvidia-smi-after.txt`。没有更改 GPU clock/power 设置。', '',
       '## 采样条件与主指标', '',
       '随机种子 20270102；冻结 CUDA 生成的原始输入，逐张量及文件 SHA256 保留在 JSON。预热：原 5 次 + 20 次；graph 捕获 100 次调用，额外 replay 5 次预热。主指标是 CUDA graph event median us/call；3 block × 50 样本 = 150 样本，每个样本是 100 次调用的均摊时间。另有 eager event 和同步端到端耗时各 150 样本。P95 线性插值，标准差为样本标准差（ddof=1）。全部原始样本/分 block 统计在 results.json。', '',
       '固定地址、热缓存重复场景，无 cache flush。graph GPU 输出与 eager 逐位相同。eager event 包含 GPU 等待 Python dispatch 的间隙；同步端到端包含分配、Python dispatch、launch、GPU 完成和同步，均排除 CPU 参考与 JIT/autotune。', '',
       '独立正式重复运行使用相同冻结输入、相同本实验生成的调优缓存，所有输入及已选 launch 配置一致；7/7 再次通过正确性，最大 median 偏移 '+f'{max(repro):.4f}%。`repeat-validation/results.json` 保存首次隔离运行，根目录结果来自随后复测。', '',
       '## 每个候选：正确性、构建与输入', '',
       '| candidate_id | 输入（均连续） | dtype | 构建/正确性 | 原断言与观测 |',
       '|---|---|---|---|---|']
shapes={'abs':'[1024,1024]','aminmax':'[4096,256], dim=1, keepdim=False',
        'conv2d':'x=[2,64,32,32], w=[64,64,3,3], b=[64]; stride/pad/dilation=1, groups=1',
        'mm':'[15,160] @ [160,1024]','mv':'[160,1024] @ [1024]',
        'softmax':'[1024,1024], dim=-1','topk':'[1048576], k=10, dim=-1, largest/sorted=True'}
for c in data['candidates']:
    op=c['operator']; m=c['correctness']['metrics']
    if op=='abs': assertion=f'abs <1e-5 / rel <1e-4；实际 {m["max_abs_err"]:.3g} / {m["max_rel_err"]:.3g}'
    elif op=='aminmax': assertion=f'min/max abs 均 <1e-2 且 min≤max；实际均 0'
    elif op=='conv2d': assertion=f'逐元素 abs≤0.01+0.01×abs(ref)；违反 {m["violations"]}/{m["total"]}；max abs={m["max_abs_err"]:.7g}'
    elif op=='mm': assertion=f'abs<1e-2 / rel<1e-2 (分母≥1e-3)；{m["max_abs_err"]:.7g} / {m["max_rel_err"]:.7g}'
    elif op=='mv': assertion=f'abs<1 / rel<1e-2 (分母≥1e-3)；{m["max_abs_err"]:.7g} / {m["max_rel_err"]:.7g}'
    elif op=='softmax': assertion=f'abs<1e-2、行和误差<1e-2、非负；实际 {m["max_abs_err"]:.7g} / {m["sum_err"]:.7g} / 通过'
    else: assertion='值/gather/排序值集合误差均<1e-2；实际全 0'
    lines.append(f'| `{c["candidate_id"]}` | {shapes[op]} | '+('fp32' if op=='abs' else 'fp16')+f' | 成功 / 通过 | {assertion} |')
lines += ['', '以上是原脚本自己计算并打印的判据；没有正确性失败被隐藏。conv2d 原判据是混合容差，所以 max absolute error >0.01 并不代表失败。topk 源码实际上调用 `torch.topk`，不是 Triton radix-select；softmax 实际为 `softmax_kernel_inner_two_pass`，不能使用 intro 中已过时的内核路径描述。', '',
          '## 统计结果', '']
for key,title in [('gpu_graph','主指标 CUDA graph event'),('eager_gpu','单次 eager CUDA event'),('e2e','同步端到端 wall-clock')]:
    lines += [f'### {title}', '', '| 算子 | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in data['candidates']:
        s=c['measurements'][key]
        lines.append(f'| {c["operator"]} | {s["n"]} | {s["mean"]:.5f} | {s["median"]:.5f} | {s["min"]:.5f} | {s["p95"]:.5f} | {s["std_sample"]:.5f} | {100*s["cv"]:.4f} |')
    lines += ['']
lines += ['正式整进程 wall time（含导入/输入处理等） '+f'{data["total_wall_seconds"]:.4f} s；每个算子的完整阶段耗时保留为 `total_operator_wall_seconds`。', '',
          '## 硬件计数器与 launch 元数据', '',
          '`ncu` 2024.3.0 已实际尝试，退出码 1，错误 `ERR_NVGPUCTRPERM`；驱动 `RmProfilingAdminOnly: 1`。因此所有候选的 cycles、instructions、IPC、L1/L2 misses/hit rates、DRAM bytes/bandwidth、SM/tensor 利用率、occupancy、load/store/warp stalls 均 **unavailable**。没有生成 .ncu-rep，也没有伪造计数器。错误原文在 `logs/ncu.csv`；完整命令和采样范围见 `README.md`。CPU perf 不是 GPU 硬件计数器，未用于替代。', '',
          '| 算子 | 已选择配置/实际路径 | registers/thread | shared bytes/CTA | spills |',
          '|---|---|---:|---:|---:|']
for c in data['candidates']:
    op=c['operator']
    if c['launch_metadata']:
        x=c['launch_metadata'][0]; meta=x['compiler_metadata']
        desc=x['symbol']+' '+str(x['constexprs'])
        if op=='aminmax': desc+='；源码 BM=8, BN=256, warps=4, grid=512'
        if op=='softmax': desc+='；源码 TILE_M=16, BLOCK_N=1024, EVEN=True, warps=4, grid=64'
        lines.append(f'| {op} | `{desc}` | {x["registers_per_thread"]} | {meta.get("shared")} | {x["spills"]} |')
    else:
        desc='pointwise_dynamic abs；LibEntry introspection 不暴露' if op=='abs' else 'torch.topk CUDA native；LibEntry introspection 不暴露'
        lines.append(f'| {op} | {desc} | unavailable | unavailable | unavailable |')
lines += ['', '此表是编译器/launch 元数据，不是硬件实测 occupancy 或动态利用率。', '',
          '## judge_input：逻辑 I/O 与推导吞吐', '',
          '| 算子 | 逻辑 bytes/call | 工作量/call | 工作/byte | 推导 GB/s | 推导 T work/s |',
          '|---|---:|---:|---:|---:|---:|']
for c in data['candidates']:
    d=c['derived']
    lines.append(f'| {c["operator"]} | {c["logical_bytes_per_call"]} | {c["work_per_call"] if c["work_per_call"] is not None else "unavailable"} | '+(f'{d["arithmetic_intensity"]:.6f}' if d['arithmetic_intensity'] is not None else 'unavailable')+f' | {d["logical_effective_GB_s"]:.5f} | '+(f'{d["work_Top_s"]:.6f}' if d['work_Top_s'] is not None else 'unavailable')+' |')
lines += ['', '全部是最小逻辑 I/O / 主指标 median 推导值，**不是硬件 DRAM 带宽**。conv2d/mm/mv 以 FMA=2 计算算术 FLOPs；abs 是逐元素 abs 次数；aminmax 是 min/max 比较估计；softmax 采用原脚本 4 次/元素的粗估（exp 计一次）；后面三种不是可直接放到算术 Roofline 的 IEEE FLOPs。topk bytes 仅含读输入下界，未包含输出/临时存储；工作量未知。未测机器持续峰值，不以静态规格冒充实测 Roofline ceiling。', '',
          '完整 `judge_input` 保留单位、原始样本、冻结输入哈希、配置、采样条件和逐项不可用指标。它允许后续 Judge 明确判断哪些量尚不能从现有数据确定。', '',
          '## winner_candidate_id 与置信度', '',
          '| 算子 | winner_candidate_id | 相对 baseline 提升 | 相对次优提升 | 独立复测 median 偏移 % |',
          '|---|---|---:|---|---:|']
for c in data['candidates']:
    lines.append(f'| {c["operator"]} | `{c["candidate_id"]}` | 0%（自身） | 不适用，无第二候选 | {c["repeat_validation"]["formal_vs_repeat_median_delta_pct"]:.4f} |')
lines += ['', '选择依据：同一算子唯一 baseline，正确性通过；没有宣称与其他候选比较后胜出。采样重复性良好不等于比较性胜出置信度。后续候选相对差异 <= max(2%, 2×双方最大CV) 时标并列/低置信度；若独立复测波动更大则提高界限，并检查 block medians。', '',
          '## 原始命令与 artifacts', '', '正式采集原始命令：', '', '```bash', data['actual_shell_command'], '```', '',
          '每个候选的原完整 benchmark 命令 `python3 Operator/benchmark/<op>_benchmark.py` 与实际隔离命令均写入 JSON；不冒称运行过原 30s 等待/60s CPU 循环。ncu 原始命令、复现/后续轮次命令见 `README.md`。', '',
          '准确共享引用：`Experiment/PASI-597/baseline/report.md`、`results.json`、`runner.py`、`README.md`、`logs/<op>.log`、`data/<op>.pt`、`source/Operator/code/<op>.py`（每份完整代码 SHA256 见 JSON）。工作目录根为问题描述提供的共享 `MulticaAgent` 检出。', '',
          '完整交付压缩包：`Experiment/PASI-597/baseline-artifacts.tar.gz`，随最终结果评论附上，包含源码、runner、冻结数据、正式/复测/预检日志与实验内新生成的 FlagGems 运行缓存。Triton 编译缓存可再生成，不打包。', '',
          '审计：最初预检让库使用默认内部 autotune cache；这些计时在 `preliminary/`，不参与正式报告/排名。正式结果已使用全新实验内缓存重测。没有访问 kope 目录、知识卡片或历史实验知识数据库，没有调用 Kope-mem，没有启动下一角色。']
(BASE/'report.md').write_text('\n'.join(lines)+'\n')
print('Formal report written; all source/input/config identity checks passed. Max repeat median delta %:', max(repro))
