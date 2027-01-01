#!/usr/bin/env python3
"""Validate completeness, select conservative winners, publish completion last."""
import json
import math
from pathlib import Path
import shutil
import time
from evaluate import HERE, ROUND, BASE, ROOT, OPS, sha, save


def metric(r):
    return r['measurements']['gpu_graph']


def main():
    baseline=json.loads((BASE/'results.json').read_text())
    manifests=[json.loads((ROUND/f'orch{i}/manifest.json').read_text()) for i in range(3)]
    expected=[c['candidate_id'] for c in baseline['candidates']]
    for manifest in manifests:
        assert set(OPS)<=set(c['operator'] for c in manifest['candidates'])
        expected.extend(c['candidate_id'] for c in manifest['candidates'])
    assert len(expected)==len(set(expected)), 'duplicate stable candidate_id'
    all_records=[json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('*/record.json'))]
    records=[r for r in all_records if not Path(r['console_log']).parent.name.endswith('_repeat')]
    repeats={r['candidate_id']:r for r in all_records if Path(r['console_log']).parent.name.endswith('_repeat')}
    target_metadata=json.loads((HERE/'target-compiler-metadata.json').read_text())
    assert set(expected)==set(r['candidate_id'] for r in records), 'incomplete/unexpected tested candidates'
    for r in records:
        assert sha(r['original_source'])==r['original_sha256']==r['manifest_record']['sha256']
        assert sha(r['candidate_source'])==r['original_sha256']
        r['repeat_validation']=repeats.get(r['candidate_id'])
        r['target_compiler_metadata']=target_metadata.get(r['candidate_id'],dict(status='unavailable'))
        if r['repeat_validation'] and not r['repeat_validation'].get('eligible'):
            r['eligible']=False
            r['selection_exclusion']='independent repeat did not pass'
        r['validity_scope']='Frozen original target assertions plus no new smoke regressions. Identical pre-existing incumbent API defects are disclosed separately and are not declared fixed.'
        r['correctness']['smoke_regression_status']=r.get('smoke',{}).get('regression_status','not_run')
    before=json.loads((HERE/'original-operator-sha256-before.json').read_text())
    after={p:sha(ROOT/p) for p in before}
    assert before==after, 'original Operator/code changed'
    save(HERE/'original-operator-sha256-after.json',after)
    payload=dict(status='ok',iteration=1,benchmark_source=str(BASE/'source/Operator/benchmark'),
        baseline_source_commit=(BASE/'source_commit.txt').read_text().strip(),
        environment=records[0]['environment'],protocol=records[0]['protocol'],
        protocol_extensions=dict(smoke_seed=20270103,smoke_source=str(HERE/'smoke_checks.py'),
            smoke_sha256=sha(HERE/'smoke_checks.py'),known_incumbent_defects=json.loads((HERE/'known-smoke-failures.json').read_text()),
            correctness_policy='Original assertions are unchanged and must pass; topk exact semantic cases must all pass. Other smoke failures identical by case and error to incumbent are documented existing API limitations, not new regressions. Any new failure excludes candidate; no numerical tolerance is relaxed.',
            repeated_comparison='Primary values are first full post-smoke scan, 150 samples. Independent repeat of incumbent and fastest/tied eligible contenders supplies another 150 samples; repetitions are separate, not silently pooled.',
            noise_rule='max(2%, 2*max(first/repeat CV), abs independent median drifts); a new candidate must beat incumbent beyond this bound in both scans. Otherwise keep incumbent.',
            gpu_concurrency='Serial subprocesses; exclusive profiler fcntl lock; nvidia-smi compute-process list checked before each process. No other GPU0 process was accepted.',
            runtime_cache='Reuse only PASI-597 baseline/cache/{flaggems,triton}; FLAGGEMS_DB_URL removed; frozen baseline/data restored before original warmup.',
            limitations='Hot fixed-address graph replay measures this exact workload; no cold-cache, dynamic-input, whole-model, or end-to-end speedup is implied.'),
        coverage=dict(expected=expected,tested=[r['candidate_id'] for r in records],failed=[r['candidate_id'] for r in records if not r.get('eligible')],untested=[]),
        input_manifests=[dict(path=str(ROUND/f'orch{i}/manifest.json'),sha256=sha(ROUND/f'orch{i}/manifest.json'),candidate_count=len(m['candidates'])) for i,m in enumerate(manifests)],
        candidates=records,winner_candidate_id={},selection={},judge_input={})
    payload['protocol']['confidence']='Multiple candidates per operator; conservative CV/drift bound and independent repeat; prefer incumbent within noise.'
    payload['protocol']['validity']=payload['protocol_extensions']['correctness_policy']
    payload['coverage']['preexisting_smoke_limitations']=[r['candidate_id'] for r in records if r.get('smoke',{}).get('existing_failures')]
    payload['coverage']['original_target_failed']=[r['candidate_id'] for r in records if r['correctness']['status']!='passed']
    payload['coverage']['new_smoke_regression_failed']=[r['candidate_id'] for r in records if r.get('smoke',{}).get('new_failures')]
    for r in records:
        r['protocol']['confidence']=payload['protocol']['confidence']
        r['protocol']['validity']=payload['protocol']['validity']
    winners={}
    for op in OPS:
        valid=sorted([r for r in records if r['operator']==op and r.get('eligible')],key=lambda r:metric(r)['median'])
        assert valid, 'No valid winner for '+op
        first=valid[0]
        incumbent=next((r for r in valid if r['candidate_id']==baseline['winner_candidate_id'][op]),None)
        selected=first
        evidence={}
        if incumbent and first is not incumbent:
            f,i=metric(first),metric(incumbent)
            fr,ir=repeats.get(first['candidate_id']),repeats.get(incumbent['candidate_id'])
            assert fr and ir and fr.get('eligible') and ir.get('eligible'), 'missing valid independent comparison'
            fm,im=metric(fr),metric(ir)
            drift_f=abs(fm['median']/f['median']-1)
            drift_i=abs(im['median']/i['median']-1)
            noise=max(.02,2*max(f['cv'],i['cv'],fm['cv'],im['cv']),drift_f,drift_i)
            gap=1-f['median']/i['median']
            repeat_gap=1-fm['median']/im['median']
            evidence=dict(fastest_candidate_id=first['candidate_id'],incumbent_candidate_id=incumbent['candidate_id'],
                          first_latency_reduction_fraction=gap,repeat_latency_reduction_fraction=repeat_gap,
                          noise_bound_fraction=noise,fastest_median_drift_fraction=drift_f,incumbent_median_drift_fraction=drift_i,
                          first_fastest_block_medians_us=[b['gpu_graph']['median'] for b in first['measurements']['blocks']],
                          first_incumbent_block_medians_us=[b['gpu_graph']['median'] for b in incumbent['measurements']['blocks']])
            if gap<=noise or repeat_gap<=noise:
                selected=incumbent
                reason='Within conservative noise bound in at least one scan; retain incumbent.'
                confidence='low comparative confidence; incumbent retained'
            else:
                reason='Both independent scans beat incumbent beyond conservative noise bound; no correctness regression.'
                confidence='high for improvement over incumbent on frozen hot graph workload'
        elif incumbent:
            reason='Incumbent has the lowest eligible primary median.'
            confidence='incumbent retained; no new candidate proven faster'
        else:
            reason='Fastest eligible candidate; incumbent is not valid.'
            confidence='no valid incumbent comparison'
        sm=metric(selected)
        tied=[]
        for r in valid:
            if r is selected: continue
            rm=metric(r)
            if abs(rm['median']/sm['median']-1)<=max(.02,2*rm['cv'],2*sm['cv']): tied.append(r['candidate_id'])
        if tied and selected is not incumbent:
            confidence+='; low confidence versus tied new candidates'
            reason+=' Selected the lowest measured median as representative of the reported tie group; unique superiority is not established.'
        others=[r for r in valid if r is not selected]
        runnerup=others[0] if others else None
        chosen_repeat=repeats.get(selected['candidate_id'])
        assert chosen_repeat and chosen_repeat.get('eligible'), 'selected winner needs independent confirmation'
        decision=dict(winner_candidate_id=selected['candidate_id'],reason=reason,confidence=confidence,
            tied_candidate_ids=tied,comparison=evidence,primary_median_us=sm['median'],
            repeat_median_us=metric(chosen_repeat)['median'],
            baseline_median_us=metric(incumbent)['median'] if incumbent else None,
            speedup_over_incumbent_percent=(metric(incumbent)['median']/sm['median']-1)*100 if incumbent else None,
            latency_reduction_over_incumbent_percent=(1-sm['median']/metric(incumbent)['median'])*100 if incumbent else None,
            historical_baseline_median_us=next(c for c in baseline['candidates'] if c['operator']==op)['measurements']['gpu_graph']['median'],
            runnerup_candidate_id=runnerup['candidate_id'] if runnerup else None,
            speedup_over_runnerup_percent=(metric(runnerup)['median']/sm['median']-1)*100 if runnerup else None)
        payload['selection'][op]=decision
        payload['winner_candidate_id'][op]=selected['candidate_id']
        dst=HERE/'winners'/(op+'.py')
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(selected['original_source'],dst)
        assert sha(dst)==selected['original_sha256']
        winners[op]=dict(candidate_id=selected['candidate_id'],origin_orchestrator=selected.get('origin_orchestrator'),
            origin_note=selected['manifest_record'].get('origin_note'),source=selected['original_source'],selected_source=str(dst),
            sha256=sha(dst),median_us=sm['median'],correctness='passed_target_and_no_new_smoke_regressions',
            existing_api_limitations=selected.get('smoke',{}).get('existing_failures',[]),base_candidate_id=selected.get('base_candidate_id'))
        payload['judge_input'][op]=dict(candidate_id=selected['candidate_id'],selection=decision,correctness=selected['correctness'],
            smoke=selected.get('smoke'),measurements=selected['measurements'],derived=selected.get('derived'),
            logical_bytes_per_call=selected.get('logical_bytes_per_call'),work_per_call=selected.get('work_per_call'),work_kind=selected.get('work_kind'),
            launch_metadata=selected.get('launch_metadata'),hardware_counters=selected.get('hardware_counters'),sampling_conditions=payload['protocol'],
            manifest_configuration={k:v for k,v in selected['manifest_record'].items() if k in ['fixed_configuration','configuration','offline_sm80']},
            target_compiler_metadata=selected.get('target_compiler_metadata'),
            metadata_scope='launch_metadata may include smoke shape compilations; manifest_configuration is source/declared or offline compiler evidence, never hardware counters.',
            limitation='Logical I/O and benchmark-estimated operation throughput are derived from hot graph medians, not measured DRAM traffic/utilization. No sustained machine ceiling was measured; hardware bottleneck confidence remains low.')
    payload['completed_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    payload['artifacts']=dict(report=str(HERE/'report.md'),results=str(HERE/'results.json'),winners=str(HERE/'winners.json'),
        raw_logs=str(HERE/'runs'),reproduce=str(HERE/'reproduce.sh'),runner=str(HERE/'runner.py'),
        target_compiler_metadata=str(HERE/'target-compiler-metadata.json'),input_audit=str(HERE/'input-audit.json'),
        runner_sha256=sha(HERE/'runner.py'),baseline_runner_sha256=sha(BASE/'runner.py'),
        source_originals_unchanged=True,original_operator_unchanged=True,attachments='Not attempted: issue documents storage_limit_reached. Shared paths are internal agent references, not delivered attachments.')
    save(HERE/'results.json',payload)
    lines=['status: **ok**','', 'iteration: **1**；21 个新候选 + 7 个 incumbent 已全部测试，未测试 0。', '',
        'benchmark_source: `'+str(BASE/'source/Operator/benchmark')+'`。复用 baseline 冻结输入、精度断言、CUDA graph 事件主指标；不修改原候选或 `Operator/code`。', '',
        '## environment','',
        'GPU0 NVIDIA A100 80GB PCIe / SM80 / 108 SM / 40 MiB L2；UUID GPU-833ea238-61de-fb95-99d0-ac9630763afd。driver 575.57.08；Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。CPU affinity 0–7，OMP/MKL/torch 8、interop 1。未更改时钟/功耗。逐次版本、精度开关、输入 hash、命令保存在 results.json 和 runs/<candidate>/。', '',
        '## 测量与正确性','',
        '主指标 graph median µs/call，越低越好。原预热 5 + 额外 20；每 graph 捕获 100 次调用，预热 replay 5 次；3 block × 50 = 150 个样本，每个样本为 100 次调用平均值。另有 eager event / 同步端到端各 150 样本。std 为 ddof=1，P95 线性插值。固定热数据，无 cache flush。graph 与 eager 输出逐位相同。候选逐个进程运行，每次启动前检查 GPU0 无其它计算进程。', '',
        '额外随机种子 20270103，所有候选与 incumbent 使用相同 smoke：不同形状/dtype、dim、keepdim、out/in-place；topk 检查索引唯一、范围、精确 gather、精确值多重集合、排序，并覆盖全零/重复值/全负值/仅十个不同正数其余零/NaN-inf/全负无穷及小形状。完整逐用例状态与错误堆栈保存在 JSON/日志。', '',
        '既有缺陷：baseline aminmax 的 `small_out` 报 Dimension out of range。原目标和其它 smoke 通过。本轮只将相同用例、相同错误标为既有 API 限制；不宣称完整 API 通过或已修复。新回归及任何原目标断言失败均排除。数值容差没有放宽。', '',
        '领先者、噪声内并列者与 incumbent 另行独立复测 150 样本。新候选在两次采样中均须超出 max(2%, 2×所有比较 CV, 独立 median 漂移) 才替换 incumbent。重复数据独立保存，不静默合并。', '',
        '## winner_candidate_id','',
        '| operator | winner | median µs | repeat µs | 相对同轮 incumbent 加速 % | 对次优加速 % | confidence |','|---|---|---:|---:|---:|---:|---|']
    def number(x): return 'unavailable' if x is None else f'{x:.5f}'
    for op,d in payload['selection'].items():
        lines.append(f"| {op} | `{d['winner_candidate_id']}` | {number(d['primary_median_us'])} | {number(d['repeat_median_us'])} | {number(d['speedup_over_incumbent_percent'])} | {number(d['speedup_over_runnerup_percent'])} | {d['confidence']} |")
    for op,d in payload['selection'].items():
        lines.extend(['',f"{op}: {d['reason']} Ties: {d['tied_candidate_ids']}. Evidence: `{json.dumps(d['comparison'],ensure_ascii=False)}`"])
    lines.extend(['','## 每候选统计、构建和正确性','',
        '| candidate_id | build | target / smoke regression | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for r in records:
        m=r.get('measurements',{}).get('gpu_graph',{})
        lines.append(f"| `{r['candidate_id']}` | {r['build']['status']} | {r['correctness']['status']} / {r.get('smoke',{}).get('regression_status','not_run')} | {m.get('n',0)} | {number(m.get('mean'))} | {number(m.get('median'))} | {number(m.get('min'))} | {number(m.get('p95'))} | {number(m.get('std_sample'))} | {number(100*m['cv'] if 'cv' in m else None)} |")
    for r in records:
        fails=[dict(name=c['name'],error=c.get('error')) for c in r.get('smoke',{}).get('cases',[]) if c['status']=='failed']
        lines.extend(['',f"`{r['candidate_id']}`: source `{r['original_source']}`; SHA256 `{r['original_sha256']}`; command `{r['command_file']}`; log `{r.get('raw_log',r['console_log'])}`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `{json.dumps(fails,ensure_ascii=False)}`."])
        if r.get('error'): lines.append('Error: `'+str(r['error'].get('message'))+'`.')
    lines.extend(['','## judge_input','',
        'ncu 未重复尝试。原始证据 `'+str(BASE/'logs/ncu.csv')+'`，SHA256 `'+sha(BASE/'logs/ncu.csv')+'`；ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1。cycles、instructions、IPC、L1/L2 misses、实际 DRAM bytes/bandwidth、SM/tensor 利用率、achieved occupancy、load/store/warp stalls 全部 unavailable。编译器 registers/shared/spills 与 launch 配置在 JSON；这些不是实测动态利用率。', '',
        '另一个不计时的串行进程对每候选仅执行一次冻结目标调用，从本进程 JIT/device cache 读取目标专属编译元数据，见 `target-compiler-metadata.json` 和 `target-metadata/<candidate>/log.txt`；没有运行 ncu。原统计行的 launch_metadata 可能包括 smoke 编译，应优先使用 target_compiler_metadata。', '',
        '| operator | logical bytes/call | work/call | work/byte | derived logical GB/s | derived T work/s |','|---|---:|---:|---:|---:|---:|'])
    for op,j in payload['judge_input'].items():
        d=j['derived']
        lines.append(f"| {op} | {j['logical_bytes_per_call']} | {j['work_per_call']} | {number(d['arithmetic_intensity'])} | {number(d['logical_effective_GB_s'])} | {number(d['work_Top_s'])} |")
    lines.extend(['','胜者目标形状的编译器/launcher 资源（静态数据，非硬件动态计数器）：','',
                  '| candidate | kernel | registers/thread | shared bytes/CTA | spills |',
                  '|---|---|---:|---:|---:|'])
    for op,j in payload['judge_input'].items():
        seen=set()
        for e in j.get('target_compiler_metadata',{}).get('metadata',[]):
            cm=e.get('compiler_metadata',{})
            shared=cm.get('shared') if isinstance(cm,dict) else None
            key=(e.get('kernel_name'),e.get('registers_per_thread'),shared,e.get('spills'))
            if key in seen: continue
            seen.add(key)
            lines.append(f"| `{j['candidate_id']}` | `{e.get('kernel_name')}` | {e.get('registers_per_thread')} | {shared} | {e.get('spills')} |")
        if not seen: lines.append(f"| `{j['candidate_id']}` | metadata not exposed | unavailable | unavailable | unavailable |")
    lines.extend(['', '这些是逻辑 I/O 下界/graph median 推导值，不能冒称实测 DRAM 带宽。mm/mv/conv2d 计 FMA=2；abs 为 abs 次数、aminmax 为比较数、softmax 为 exp 计一次的原脚本粗估，不是 IEEE FLOPs；topk work unavailable。未测持续峰值，不能据此单独定性计算/内存瓶颈。Judge 指标不足不阻塞后续轮次。', '',
        '## coverage','', 'expected: `'+json.dumps(expected)+'`','',
        'tested: `'+json.dumps(payload['coverage']['tested'])+'`','',
        'failed/excluded: `'+json.dumps(payload['coverage']['failed'])+'`','', 'untested: `[]`', '',
        '## artifacts 与复现','',
        'finalize 前还需读取目标编译器元数据：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 taskset -c 0-7 python3 -u Experiment/PASI-597/round1/profile/compiler_metadata.py`。该额外调用不计入延迟样本。', '',
        '所有路径均为共享检出内 Agent 读取引用；不是已交付用户的附件。完整胜者为 `winners/<operator>.py`，逐字节复制，完整来源/哈希在 `winners.json`。主结果 `results.json` 包含全部候选、150 个原始样本、统计分布、复测、逐 block median、单位、命令、源码来源、输入/编译元数据。原始失败源码保留，错误日志无删减。', '',
        '复现：从共享仓库根运行 `python3 -u Experiment/PASI-597/round1/profile/evaluate.py --mode incumbent`，随后 `--mode manifests`，随后 `--mode repeat`，最后运行 `python3 Experiment/PASI-597/round1/profile/finalize.py`。初始 incumbent 发现日志在 `incumbent/`；统一已确认限制在 `known-smoke-failures.json`。每次实际完整 argv/environment/cwd 在 `runs/<candidate>/command.json`，命令汇总 `reproduce.sh`。重跑会替换 profile 产物，应先复制本目录以保存这次原始结果。', '',
        '审计：没有读取 kope 目录/卡片/SQLite/历史经验库，没有调用 Kope-mem，没有记忆写入。只使用本 PASI-597 实验生成的运行缓存，没有提交/推送/PR，没有修改原始算子或候选，没有联系下一角色。未重试已知满配额附件。'])
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    # The last atomic output is the authoritative completion marker.
    save(HERE/'winners.json',dict(iteration=1,status='ok',winners=winners,
        note='origin_orchestrator=null means original repository baseline, no producing orchestrator exists; exact origin source is supplied. Existing API limitations are disclosed, not repaired.',
        results_sha256=sha(HERE/'results.json'),report_sha256=sha(HERE/'report.md')))
    print(json.dumps(payload['selection'],indent=2))


if __name__=='__main__': main()
