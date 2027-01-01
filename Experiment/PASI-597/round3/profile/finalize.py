#!/usr/bin/env python3
"""Validate completeness, select conservative winners, publish completion last."""
import json
import math
from pathlib import Path
import shutil
import time
from evaluate import HERE, ROUND, BASE, ROOT, OPS, sha, save, PREVIOUS, INCUMBENTS


def metric(r):
    return r['measurements']['gpu_graph']


def main():
    baseline=json.loads((BASE/'results.json').read_text())
    manifests=[json.loads((ROUND/f'orch{i}/manifest.json').read_text()) for i in range(3)]
    expected=[c['candidate_id'] for c in INCUMBENTS.values()]
    original_references=json.loads((HERE/'original-reference-input.json').read_text())
    expected.extend(c['candidate_id'] for c in original_references if c['candidate_id'] not in expected)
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
        assert sha(r.get('candidate_source',str(Path(r['command_file']).parent/'input'/(r['operator']+'.py'))))==r['original_sha256']
        r['repeat_validation']=repeats.get(r['candidate_id'])
        r['target_compiler_metadata']=target_metadata.get(r['candidate_id'],dict(status='unavailable'))
        if r.get('eligible') and r['repeat_validation'] and not r['repeat_validation'].get('eligible'):
            r['eligible']=False
            r['selection_exclusion']='independent repeat did not pass'
        r.setdefault('hardware_counters',dict(status='unavailable',reason='Baseline ncu ERR_NVGPUCTRPERM; not retried'))
        r['hardware_counters']['sampling_conditions']='No hardware counter sampling in round 3; permission failure established by baseline ncu evidence. Latency sampling is separate.'
        r['hardware_counters']['metrics']={key:dict(value=None,unit=unit,status='unavailable') for key,unit in {
            'cycles':'cycles','instructions':'instructions','IPC':'instructions/cycle','L1_load_misses':'misses',
            'L2_misses':'misses','DRAM_bytes':'bytes/call','DRAM_bandwidth':'GB/s','SM_utilization':'%',
            'tensor_utilization':'%','achieved_occupancy':'%','load_store_stalls':'cycles','warp_stalls':'cycles'}.items()}
        r['validity_scope']='Frozen original target assertions plus no new smoke regressions. Current incumbent defects are freshly observed; new aminmax candidates must pass small_out. Incumbent limitations are disclosed, not declared fixed.'
        r['compatibility_requirement_failures']=[c['name'] for c in r.get('smoke',{}).get('cases',[]) if c['status']=='failed' and c['name']=='small_out' and r['operator']=='aminmax' and not r['manifest_record'].get('is_incumbent') and not r['manifest_record'].get('original_baseline_reference')]
        if r['compatibility_requirement_failures']:
            r['eligible']=False
            r['selection_exclusion']='New aminmax candidate did not meet mandatory round-3 small_out compatibility requirement; legacy waiver forbidden.'
        if r['correctness']['status']=='passed':
            r['correctness']['classification']=('passed_target_and_all_smoke_checks' if r.get('smoke',{}).get('status')=='passed' else 'target_correctness_passed_with_legacy_api_failure' if r.get('smoke',{}).get('existing_failures') and not r.get('smoke',{}).get('new_failures') else 'target_passed_but_new_smoke_failure')
        r['correctness']['smoke_regression_status']=r.get('smoke',{}).get('regression_status','not_run')
    # Verify controlled inputs and precision against the unchanged baseline.
    baseline_rows={r['operator']:r for r in baseline['candidates']}
    for r in all_records:
        if 'data' not in r: continue
        old=baseline_rows[r['operator']]
        assert r['benchmark_sha256']==old['benchmark_sha256'], 'original benchmark changed'
        assert r['attributes']==old['attributes'], 'target attributes changed'
        assert r['data']['sha256']==old['data']['sha256'], 'frozen tensor file changed'
        assert r['data']['tensors']==old['data']['tensors'], 'tensor contents/layout changed'
        for key in ['allow_tf32_matmul','allow_tf32_cudnn','cudnn_benchmark','python_executable','torch','torch_cuda','triton','flag_gems','numpy','gpu','cpu_affinity','torch_cpu_threads','torch_interop_threads','cuda_visible_devices','omp_num_threads','mkl_num_threads','triton_cache_dir','flaggems_cache_dir']:
            assert r['environment'][key]==old.get('environment',baseline['environment'])[key], 'precision changed'
    assert sha(HERE/'smoke_checks.py')==sha(PREVIOUS/'smoke_checks.py'), 'smoke set changed'
    for i in range(3):
        assert json.loads((HERE/'manifests'/f'orch{i}.json').read_text())==manifests[i], 'manifest changed after measurement'
    before=json.loads((HERE/'original-operator-sha256-before.json').read_text())
    after={p:sha(ROOT/p) for p in before}
    assert before==after, 'original Operator/code changed'
    save(HERE/'original-operator-sha256-after.json',after)
    payload=dict(status='ok',iteration=3,benchmark_source=str(BASE/'source/Operator/benchmark'),
        baseline_source_commit=(BASE/'source_commit.txt').read_text().strip(),
        environment=records[0]['environment'],protocol=records[0]['protocol'],
        protocol_extensions=dict(smoke_seed=20270103,smoke_source=str(HERE/'smoke_checks.py'),
            smoke_sha256=sha(HERE/'smoke_checks.py'),known_incumbent_defects=json.loads((HERE/'known-smoke-failures.json').read_text()),
            correctness_policy='Original assertions are unchanged and must pass; topk exact semantic cases must all pass. Other smoke failures identical by case and error to freshly retested incumbent are documented existing API limitations; aminmax small_out is mandatory for every new candidate, with no legacy waiver. Any new failure excludes candidate; no numerical tolerance is relaxed.',
            repeated_comparison='Primary values are first full post-smoke scan, 150 samples. Independent repeat of incumbent, fastest/tied eligible contenders and all aminmax interface repairs supplies another 150 samples; repetitions are separate, not silently pooled.',
            noise_rule='max(2%, 2*max(first/repeat CV), abs independent median drifts); a new candidate must beat incumbent beyond this bound in both scans. Otherwise keep incumbent when correctness is equivalent; prefer a verified interface repair tied within noise, with no speedup claim.',
            gpu_concurrency='Serial subprocesses; exclusive profiler fcntl lock; nvidia-smi compute-process list checked before each process. No other GPU0 process was accepted.',
            runtime_cache='Reuse only PASI-597 baseline/cache/{flaggems,triton}; FLAGGEMS_DB_URL removed; frozen baseline/data restored before original warmup.',
            limitations='Hot fixed-address graph replay measures this exact workload; no cold-cache, dynamic-input, whole-model, or end-to-end speedup is implied.'),
        coverage=dict(expected=expected,tested=[r['candidate_id'] for r in records],failed=[r['candidate_id'] for r in records if not r.get('eligible')],untested=[]),
        input_manifests=[dict(path=str(ROUND/f'orch{i}/manifest.json'),sha256=sha(ROUND/f'orch{i}/manifest.json'),candidate_count=len(m['candidates'])) for i,m in enumerate(manifests)],
        candidates=records,winner_candidate_id={},selection={},judge_input={})
    payload['raw_artifact_interpretation']='runner.py remains byte-identical. runs/<id>/results.json is the unmodified harness output. runs/<id>/record.json and this consolidated results.json additionally apply the original-reference-only diagnostic exclusion: r0 aminmax with legacy small_out failure is never eligible, even when the harness local no-new-regression gate allows target diagnostic timing.'
    payload['control_audit']=dict(frozen_inputs_match_baseline=True,software_device_threads_and_precision_match_baseline=True,precision_flags_match_baseline=True,smoke_unchanged_from_round1=True,incumbent_legacy_reobserved=True,new_aminmax_small_out_required=True)
    payload['protocol']['confidence']='Multiple candidates per operator; conservative CV/drift bound and independent repeat; prefer incumbent within noise.'
    payload['protocol']['validity']=payload['protocol_extensions']['correctness_policy']
    payload['coverage']['expected_count']=len(expected)
    payload['coverage']['new_candidate_count']=sum(len(m['candidates']) for m in manifests)
    payload['coverage']['original_reference_count']=len(original_references)
    payload['coverage']['non_submission_controls']=[dict(origin_orchestrator=i,control=c,note='Explicitly non-submitted attribution control; not a ranked candidate and not included in formal expected/tested counts.') for i,m in enumerate(manifests) for c in m.get('non_submission_controls',[])]
    payload['coverage']['original_reference_candidate_ids']=[r['candidate_id'] for r in original_references]
    payload['incumbent_input']=dict(path=str(PREVIOUS/'winners.json'),sha256=sha(PREVIOUS/'winners.json'),iteration=2)
    payload['coverage']['preexisting_smoke_limitations']=[r['candidate_id'] for r in records if r.get('smoke',{}).get('existing_failures')]
    payload['coverage']['original_target_failed']=[r['candidate_id'] for r in records if r['correctness']['status']=='failed']
    payload['coverage']['original_target_not_verified']=[r['candidate_id'] for r in records if r['correctness']['status'] not in ['passed','failed']]
    payload['coverage']['build_failed']=[r['candidate_id'] for r in records if r['build']['status'] in ['failed','failed_or_timed_out']]
    payload['coverage']['new_smoke_regression_failed']=[r['candidate_id'] for r in records if r.get('smoke',{}).get('new_failures')]
    for r in records:
        r['protocol']['confidence']=payload['protocol']['confidence']
        r['protocol']['validity']=payload['protocol']['validity']
    winners={}
    for op in OPS:
        valid=sorted([r for r in records if r['operator']==op and r.get('eligible')],key=lambda r:metric(r)['median'])
        assert valid, 'No valid winner for '+op
        first=valid[0]
        incumbent=next((r for r in valid if r['candidate_id']==INCUMBENTS[op]['candidate_id']),None)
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
        # Predeclared interface-fix preference applies only inside BOTH scans' noise.
        # New aminmax candidates already passed a stricter small_out gate.
        if incumbent and selected is incumbent:
            old_failures={c['name'] for c in incumbent.get('smoke',{}).get('cases',[]) if c['status']=='failed'}
            repairs=[]
            for candidate in valid:
                if candidate is incumbent: continue
                failures={c['name'] for c in candidate.get('smoke',{}).get('cases',[]) if c['status']=='failed'}
                if not failures < old_failures: continue
                cr=repeats.get(candidate['candidate_id']); ir=repeats.get(incumbent['candidate_id'])
                if not cr or not ir or not cr.get('eligible') or not ir.get('eligible'): continue
                c,i,cm,im=metric(candidate),metric(incumbent),metric(cr),metric(ir)
                noise=max(.02,2*max(c['cv'],i['cv'],cm['cv'],im['cv']),abs(cm['median']/c['median']-1),abs(im['median']/i['median']-1))
                evidence.setdefault('compatibility_repair_comparisons',[]).append(dict(candidate_id=candidate['candidate_id'],first_relative_latency_change=c['median']/i['median']-1,repeat_relative_latency_change=cm['median']/im['median']-1,noise_bound_fraction=noise,within_noise_both=abs(c['median']/i['median']-1)<=noise and abs(cm['median']/im['median']-1)<=noise))
                if abs(c['median']/i['median']-1)<=noise and abs(cm['median']/im['median']-1)<=noise:
                    repairs.append((candidate,noise))
            if not repairs and old_failures and evidence.get('compatibility_repair_comparisons'):
                reason+=' Interface repairs were evaluated, but none lay within the fixed noise bound in both scans; the legacy defect remains disclosed.'
                closest=min(evidence['compatibility_repair_comparisons'],key=lambda v:abs(v['first_relative_latency_change']))
                if abs(closest['first_relative_latency_change'])<=closest['noise_bound_fraction']+.005:
                    confidence+='; closest interface repair is near the noise boundary, so its small performance cost has low comparative confidence'
            if repairs:
                selected,repair_noise=min(repairs,key=lambda pair:metric(pair[0])['median'])
                reason='Verified incumbent interface defect repaired with no new regression; both scans fall in the same noise interval. Selected by predeclared compatibility tie rule; speedup is not established.'
                confidence='high for observed interface repair; low for any performance difference'
                evidence.update(compatibility_preference=True,repaired_cases=sorted(old_failures-{c['name'] for c in selected.get('smoke',{}).get('cases',[]) if c['status']=='failed'}),repair_noise_bound_fraction=repair_noise)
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
        selected_failures={c['name'] for c in selected.get('smoke',{}).get('cases',[]) if c['status']=='failed'}
        incumbent_failures={c['name'] for c in incumbent.get('smoke',{}).get('cases',[]) if c['status']=='failed'} if incumbent else set()
        decision['incumbent_candidate_id']=incumbent['candidate_id'] if incumbent else INCUMBENTS[op]['candidate_id']
        decision['incumbent_median_us']=metric(incumbent)['median'] if incumbent else None
        decision['ratio_interpretation']='Observed first-scan throughput ratio; improvement is proven only when performance_gain_over_incumbent_proven=true. Interface-repair ties do not establish speedup.'
        decision['interface_repaired_cases']=sorted(incumbent_failures-selected_failures)
        decision['performance_gain_over_incumbent_proven']=bool(incumbent and selected is not incumbent and not evidence.get('compatibility_preference') and evidence.get('first_latency_reduction_fraction',0)>evidence.get('noise_bound_fraction',1) and evidence.get('repeat_latency_reduction_fraction',0)>evidence.get('noise_bound_fraction',1))
        payload['selection'][op]=decision
        payload['winner_candidate_id'][op]=selected['candidate_id']
        dst=HERE/'winners'/(op+'.py')
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(selected['original_source'],dst)
        assert sha(dst)==selected['original_sha256']
        winners[op]=dict(candidate_id=selected['candidate_id'],origin_orchestrator=selected.get('origin_orchestrator'),
            origin_note=selected['manifest_record'].get('origin_note'),source=selected['original_source'],selected_source=str(dst),
            sha256=sha(dst),median_us=sm['median'],correctness='passed_target_and_no_new_smoke_regressions',
            smoke_correctness=selected.get('smoke',{}).get('status','not_run'),correctness_scope='Original target assertions and no new smoke regressions; listed incumbent API limitations remain failures, not fixes.',
            existing_api_limitations=selected.get('smoke',{}).get('existing_failures',[]),base_candidate_id=selected.get('base_candidate_id'),original_baseline_reference=selected['manifest_record'].get('original_baseline_reference',False))
        payload['judge_input'][op]=dict(candidate_id=selected['candidate_id'],selection=decision,correctness=selected['correctness'],
            smoke=selected.get('smoke'),measurements=selected['measurements'],derived=selected.get('derived'),
            logical_bytes_per_call=selected.get('logical_bytes_per_call'),work_per_call=selected.get('work_per_call'),work_kind=selected.get('work_kind'),
            launch_metadata=selected.get('launch_metadata'),hardware_counters=selected.get('hardware_counters'),sampling_conditions=payload['protocol'],
            manifest_configuration={k:v for k,v in selected['manifest_record'].items() if k in ['fixed_configuration','configuration','offline_sm80']},
            target_compiler_metadata=selected.get('target_compiler_metadata'),
            metadata_scope='launch_metadata may include smoke shape compilations; manifest_configuration is source/declared or offline compiler evidence, never hardware counters.',
            limitation='Logical I/O and benchmark-estimated operation throughput are derived from hot graph medians, not measured DRAM traffic/utilization. No sustained machine ceiling was measured; hardware bottleneck confidence remains low.')
    # Same-round r0 comparison, with independent repeat drift and explicit diagnostics.
    for op in OPS:
        d=payload['selection'][op]
        ref=next(r for r in records if r['operator']==op and r['manifest_record'].get('original_baseline_reference'))
        selected=next(r for r in records if r['candidate_id']==d['winner_candidate_id'])
        rm=ref.get('measurements',{}).get('gpu_graph')
        sm=metric(selected)
        rr=repeats.get(ref['candidate_id'])
        sr=repeats.get(selected['candidate_id'])
        ref_repeat=rr.get('measurements',{}).get('gpu_graph') if rr else None
        selected_repeat=sr.get('measurements',{}).get('gpu_graph') if sr else None
        noise=max(.02,2*max(rm['cv'],sm['cv'],ref_repeat['cv'],selected_repeat['cv']),abs(ref_repeat['median']/rm['median']-1),abs(selected_repeat['median']/sm['median']-1)) if rm and ref_repeat and selected_repeat else None
        gap=1-sm['median']/rm['median'] if rm else None
        repgap=1-selected_repeat['median']/ref_repeat['median'] if ref_repeat and selected_repeat else None
        proven=bool(gap is not None and noise is not None and gap>noise and repgap>noise)
        d['same_round_original_baseline_reference']=dict(candidate_id=ref['candidate_id'],source=ref['original_source'],sha256=ref['original_sha256'],
            target_correctness=ref['correctness'],smoke_status=ref.get('smoke',{}).get('status'),existing_api_failures=ref.get('smoke',{}).get('existing_failures',[]),
            scope=ref.get('measurement_scope'),eligible=ref.get('eligible'),median_us=rm['median'] if rm else None,repeat_median_us=ref_repeat['median'] if ref_repeat else None,
            measurements=ref.get('measurements'),speedup_ratio=rm['median']/sm['median'] if rm else None,speedup_percent=(rm['median']/sm['median']-1)*100 if rm else None,
            latency_reduction_fraction=gap,repeat_latency_reduction_fraction=repgap,noise_bound_fraction=noise,
            performance_gain_proven=proven,confidence=('high on this frozen hot graph target' if proven else 'low or no improvement beyond observed noise'),
            limitation='Original target diagnostic timing remains comparable when the separately disclosed small_out API fails; a defective original reference cannot replace a repaired winner.')
        payload['judge_input'][op]['selection']=d
    audit=json.loads((HERE/'input-audit.json').read_text())
    audit['manifests']=[dict(source=str(ROUND/f'orch{i}/manifest.json'),sha256=sha(ROUND/f'orch{i}/manifest.json'),candidates=[dict(candidate_id=c['candidate_id'],operator=c['operator'],source=c.get('source') or c.get('candidate_source') or c.get('code_path'),sha256=c.get('sha256') or c.get('source_sha256')) for c in m['candidates']]) for i,m in enumerate(manifests)]
    save(HERE/'input-audit.json',audit)
    payload['completed_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    payload['artifacts']=dict(report=str(HERE/'report.md'),results=str(HERE/'results.json'),winners=str(HERE/'winners.json'),
        raw_logs=str(HERE/'runs'),reproduce=str(HERE/'reproduce.sh'),reproduce_entrypoint=str(HERE/'run-all.sh'),reference_input=str(HERE/'original-reference-input.json'),metadata_plan=str(HERE/'metadata-collection-plan.json'),metadata_command=str(HERE/'metadata-command.json'),gpu_snapshot=str(HERE/'logs/gpu-environment.csv'),runner=str(HERE/'runner.py'),
        target_compiler_metadata=str(HERE/'target-compiler-metadata.json'),input_audit=str(HERE/'input-audit.json'),
        metadata_collector=str(HERE/'collect_metadata.py'),harness_provenance=str(HERE/'harness-provenance.json'),incumbent_smoke_observed=str(HERE/'incumbent-smoke-observed.json'),
        runner_sha256=sha(HERE/'runner.py'),baseline_runner_sha256=sha(BASE/'runner.py'),
        source_originals_unchanged=True,original_operator_unchanged=True,attachments='Not attempted: issue documents storage_limit_reached. Shared paths are internal agent references, not delivered attachments.')
    save(HERE/'results.json',payload)
    lines=['status: **ok**','', 'iteration: **3**；全部 manifest 候选、7 个 incumbent 及 7 个同轮 r0 原始 reference 已测试，未测试 0；准确数目见 coverage。', '',
        'benchmark_source: `'+str(BASE/'source/Operator/benchmark')+'`。复用 baseline 冻结输入、精度断言、CUDA graph 事件主指标；不修改原候选或 `Operator/code`。', '',
        '## environment','',
        'GPU0 NVIDIA A100 80GB PCIe / SM80 / 108 SM / 40 MiB L2；UUID GPU-833ea238-61de-fb95-99d0-ac9630763afd。driver 575.57.08；Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0、NumPy 2.2.6。CPU affinity 0–7，OMP/MKL/torch 8、interop 1。未更改或锁定时钟/功耗，空闲降频可能发生；实际快照在 logs/gpu-environment.csv。逐次版本、精度开关、输入 hash、命令保存在 results.json 和 runs/<candidate>/。', '',
        '## 测量与正确性','',
        '主指标 graph median µs/call，越低越好。原预热 5 + 额外 20；每 graph 捕获 100 次调用，预热 replay 5 次；3 block × 50 = 150 个样本，每个样本为 100 次调用平均值。另有 eager event / 同步端到端各 150 样本。std 为 ddof=1，P95 线性插值。固定热数据，无 cache flush。graph 与 eager 输出逐位相同。候选逐个进程运行，每次启动前检查 GPU0 无其它计算进程。', '',
        '额外随机种子 20270103，所有候选与 incumbent 使用相同 smoke：不同形状/dtype、dim、keepdim、out/in-place；topk 检查索引唯一、范围、精确 gather、精确值多重集合、排序，并覆盖全零/重复值/全负值/仅十个不同正数其余零/NaN-inf/全负无穷及小形状。完整逐用例状态与错误堆栈保存在 JSON/日志。', '',
        '既有缺陷按本轮 incumbent 真实 smoke 重新确认：r1_o1_aminmax 的 small_out 报 Dimension out of range。仅 incumbent 标记此遗留限制；本轮新 aminmax 必须通过 small_out，否则排除。第 1 轮已修复的问题不得继续豁免。原目标断言与全部 smoke 集合及数值容差保持不变。', '',
        '领先者、噪声内并列者、aminmax 接口修复者与 incumbent 另行独立复测 150 样本。新候选在两次采样中均须超出 max(2%, 2×所有比较 CV, 独立 median 漂移) 才因性能替换 incumbent；若接口修复者两次均在相同噪声内且无新增回归，按预先约定优先修复者，不宣称提速。重复数据独立保存，不静默合并。', '',
        '## winner_candidate_id','',
        '| operator | winner | median µs | repeat µs | 相对 incumbent 观测速率变化 % | 相对次优观测速率变化 % | confidence |','|---|---|---:|---:|---:|---:|---|']
    def number(x): return 'unavailable' if x is None else f'{x:.5f}'
    for op,d in payload['selection'].items():
        lines.append(f"| {op} | `{d['winner_candidate_id']}` | {number(d['primary_median_us'])} | {number(d['repeat_median_us'])} | {number(d['speedup_over_incumbent_percent'])} | {number(d['speedup_over_runnerup_percent'])} | {d['confidence']} |")
    for op,d in payload['selection'].items():
        lines.extend(['',f"{op}: {d['reason']} Ties: {d['tied_candidate_ids']}. Interface repairs: {d['interface_repaired_cases']}; performance gain proven versus incumbent: {d['performance_gain_over_incumbent_proven']}. Evidence: `{json.dumps(d['comparison'],ensure_ascii=False)}`"])
    lines.extend(['','## 每候选统计、构建和正确性','',
        '| candidate_id | build | target / smoke / regression | n | mean µs | median µs | min µs | P95 µs | std µs | CV % |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for r in records:
        m=r.get('measurements',{}).get('gpu_graph',{})
        lines.append(f"| `{r['candidate_id']}` | {r['build']['status']} | {r['correctness']['status']} / {r.get('smoke',{}).get('status','not_run')} / {r.get('smoke',{}).get('regression_status','not_run')} | {m.get('n',0)} | {number(m.get('mean'))} | {number(m.get('median'))} | {number(m.get('min'))} | {number(m.get('p95'))} | {number(m.get('std_sample'))} | {number(100*m['cv'] if 'cv' in m else None)} |")
    for r in records:
        fails=[dict(name=c['name'],error=c.get('error')) for c in r.get('smoke',{}).get('cases',[]) if c['status']=='failed']
        lines.extend(['',f"`{r['candidate_id']}`: source `{r['original_source']}`; SHA256 `{r['original_sha256']}`; command `{r['command_file']}`; log `{r.get('raw_log',r['console_log'])}`; hardware counters unavailable (baseline ERR_NVGPUCTRPERM). Smoke failures: `{json.dumps(fails,ensure_ascii=False)}`."])
        if r.get('selection_exclusion'): lines.append('Exclusion: '+r['selection_exclusion'])
        if r.get('error'): lines.append('Error: `'+str(r['error'].get('message'))+'`.')
    lines.extend(['','## judge_input','',
        'ncu 未重复尝试。原始证据 `'+str(BASE/'logs/ncu.csv')+'`，SHA256 `'+sha(BASE/'logs/ncu.csv')+'`；ERR_NVGPUCTRPERM / RmProfilingAdminOnly=1。cycles、instructions、IPC、L1/L2 misses、实际 DRAM bytes/bandwidth、SM/tensor 利用率、achieved occupancy、load/store/warp stalls 全部 unavailable。编译器 registers/shared/spills 与 launch 配置在 JSON；这些不是实测动态利用率。', '',
        '静态编译信息按完整源码 SHA256、冻结目标 tensor 元数据和相同 SM80/软件/精度/缓存环境匹配复用 round1/round2；每项 reuse_provenance 保存原文件、哈希、candidate_id 和日志，metadata_recollected=false。新源码仅用一个不计时的串行进程逐项执行一次目标调用，单项异常保留。计划见 metadata-collection-plan.json。未暴露项保持缺失；这些数据均非硬件计数器。', '',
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
        '## coverage','', 'Manifest 中标为 non_submission_controls 的归因 control 不属于提交候选；保留在 JSON coverage.non_submission_controls 及 manifest 快照，不参与正式排名或 expected/tested 计数。','', 'expected: `'+json.dumps(expected)+'`','',
        'tested: `'+json.dumps(payload['coverage']['tested'])+'`','',
        'failed/excluded: `'+json.dumps(payload['coverage']['failed'])+'`','', 'untested: `[]`', '',
        '## artifacts 与复现','',
        'finalize 前运行 collect_metadata.py：先按完整源码/目标/环境复用本实验既有静态 metadata；其余有效候选用一个不计时进程串行采集。失败者不重新执行 kernel。正式 correctness/timing 始终逐候选独立子进程。', '',
        'runner.py 保持逐字节不变；runs/<id>/results.json 是原始子进程输出，controller 的 record.json 与本轮统一 results.json 另行施加 r0 aminmax 仅诊断、不得胜出的排除规则，排名以统一结果为准。所有路径均为共享检出内 Agent 读取引用；不是已交付用户的附件。完整胜者为 `winners/<operator>.py`，逐字节复制，完整来源/哈希在 `winners.json`。主结果 `results.json` 包含全部候选、150 个原始样本、统计分布、复测、逐 block median、单位、命令、源码来源、输入/编译元数据。原始失败源码保留，错误日志无删减。', '',
        '复现：从共享仓库根运行 `python3 -u Experiment/PASI-597/round3/profile/evaluate.py --mode incumbent`，随后 `--mode references`，随后 `--mode manifests`，随后 `--mode repeat`，随后 `CUDA_VISIBLE_DEVICES=0 python3 -u Experiment/PASI-597/round3/profile/collect_metadata.py`，最后运行 `python3 Experiment/PASI-597/round3/profile/finalize.py`。实际 incumbent 发现依据在 `incumbent-smoke-observed.json` 和 `runs/r1_*/`；统一已确认限制在 `known-smoke-failures.json`。每次实际完整 argv/environment/cwd 在 `runs/<candidate>/command.json`，命令汇总 `reproduce.sh`。重跑会替换 profile 产物，应先复制本目录以保存这次原始结果。', '',
        '审计：没有读取 kope 目录/卡片/SQLite/历史经验库，没有调用 Kope-mem，没有记忆写入。只使用本 PASI-597 实验生成的运行缓存，没有提交/推送/PR，没有修改原始算子或候选，没有联系下一角色。未重试已知满配额附件。'])
    lines.extend(['','## 同轮原始 r0 对照','',
        '所有原始 reference 在本轮同设备、冻结输入、计时协议下独立重测，且再次独立复测；未用历史 r0 延迟冒充同轮数据。aminmax r0 small_out 同 case/同 error 仅允许原目标诊断计时，分类 target_correctness_passed_with_legacy_api_failure，eligible=false；不授予新候选豁免。', '',
        '| operator | r0 reference median us | final winner median us | r0/winner ratio | observed speedup % | noise bound % | confidence |',
        '|---|---:|---:|---:|---:|---:|---|'])
    for op,d in payload['selection'].items():
        ref=d['same_round_original_baseline_reference']
        lines.append(f"| {op} | {number(ref['median_us'])} | {number(d['primary_median_us'])} | {number(ref['speedup_ratio'])} | {number(ref['speedup_percent'])} | {number(100*ref['noise_bound_fraction'] if ref['noise_bound_fraction'] is not None else None)} | {ref['confidence']} |")
    lines.extend(['','## 静态信息复用审计','', '本阶段不计时，也不替代独立计时或硬件计数器。逐候选复用来源及完整匹配条件见 target-compiler-metadata.json；新的单进程采集异常逐项记录。','', '| candidate | status | recollected | original candidate | original metadata |','|---|---|---|---|---|'])
    for cid,e in target_metadata.items():
        provenance=e.get('reuse_provenance',{})
        lines.append(f"| `{cid}` | {e.get('status')} | {e.get('metadata_recollected')} | {provenance.get('original_candidate_id')} | `{provenance.get('metadata_file',e.get('log'))}` |")
    (HERE/'report.md').write_text('\n'.join(lines)+'\n')
    # The last atomic output is the authoritative completion marker.
    save(HERE/'winners.json',dict(iteration=3,status='ok',winners=winners,
        note='Origins preserve producing orchestrator 0/1/2, including previous winners. Exact original sources and byte-identical selected copies are supplied. Interface repair selection is distinguished from measured speedup.',
        results_sha256=sha(HERE/'results.json'),report_sha256=sha(HERE/'report.md')))
    print(json.dumps(payload['selection'],indent=2))


if __name__=='__main__': main()
