"""Assemble this round's completed workers using static checks only.

No candidate module is imported and no CUDA work is executed. manifest.json
is published only after all code, patches, checks and the report are written.
"""
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import py_compile


OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent.parent
OPS = ["abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk"]
GROUPS = ["elementwise", "linear_conv", "selection"]
ALLOWED_HOST_CHANGES = {
    "abs": {"abs", "abs_"},
    "aminmax": {"aminmax"},
    "conv2d": {"Conv2d.forward"},
    "mm": {"mm", "mm_out"},
    "mv": {"mv"},
    "softmax": {"softmax_out"},
    "topk": {"topk"},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def functions(tree, prefix=""):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[prefix + node.name] = node
        elif isinstance(node, ast.ClassDef):
            result.update(functions(node, prefix + node.name + "."))
    return result


def dump(node):
    return ast.dump(node, include_attributes=False)


def main():
    assert not (OUT / "manifest.json").exists(), "Completion marker already exists"
    audit = json.loads((OUT / "input-audit.json").read_text())
    for path, expected in audit["input_sha256"].items():
        assert sha(Path(path)) == expected, f"Input changed: {path}"
    analysis = json.loads((EXPERIMENT / "round1/analyze/plans.json").read_text())
    plans = {p["operator"]: p for p in analysis["plans"] if p["orchestrator"] == 2}
    inputs = {p["operator"]: p for p in analysis["operator_inputs"]}
    workers = []
    rows = {}
    for group in GROUPS:
        path = OUT / "workers" / group / "result.json"
        worker = json.loads(path.read_text())
        assert worker["status"] == "ok", (group, worker["status"])
        assert not worker.get("failed_workers"), (group, worker["failed_workers"])
        workers.append({"worker": group, "status": "ok", "result": str(path)})
        for row in worker["candidates"]:
            op = row["operator"]
            assert op not in rows, f"Duplicate operator: {op}"
            rows[op] = row
    assert set(rows) == set(OPS)
    (OUT / "candidates").mkdir(exist_ok=True)
    (OUT / "patches").mkdir(exist_ok=True)
    (OUT / "checks").mkdir(exist_ok=True)
    candidates, checks = [], []
    for op in OPS:
        row, plan, original = rows[op], plans[op], inputs[op]
        assert row["candidate_id"] == "r1_o2_" + op
        assert row["plan_id"] == plan["plan_id"]
        assert row["base_candidate_id"] == original["base_candidate_id"]
        source = Path(row["source"])
        assert source.is_relative_to(OUT / "workers")
        assert sha(source) == row["sha256"], f"Worker hash mismatch: {op}"
        baseline = Path(original["current_source"])
        old, new = baseline.read_text(), source.read_text()
        old_tree, new_tree = ast.parse(old), ast.parse(new)
        assert dump(old_tree) != dump(new_tree), f"No executable change: {op}"
        old_functions, new_functions = functions(old_tree), functions(new_tree)
        changed, unchanged = [], []
        for name, old_fn in old_functions.items():
            assert name in new_functions, f"Removed function: {op}:{name}"
            new_fn = new_functions[name]
            assert dump(old_fn.args) == dump(new_fn.args), f"Signature changed: {op}:{name}"
            if dump(old_fn) != dump(new_fn):
                assert name in ALLOWED_HOST_CHANGES[op], f"Unexpected change: {op}:{name}"
                changed.append(name)
            else:
                unchanged.append(name)
                assert ast.get_source_segment(old, old_fn) == ast.get_source_segment(new, new_fn)
        target = OUT / "candidates" / (op + ".py")
        target.write_bytes(source.read_bytes())
        py_compile.compile(str(target), cfile=str(OUT / "checks" / (op + ".pyc")), doraise=True)
        patch = OUT / "patches" / (op + ".patch")
        patch.write_text("".join(difflib.unified_diff(
            old.splitlines(True), new.splitlines(True),
            fromfile=str(baseline), tofile=str(target))))
        checks.append({"operator": op, "syntax": "passed", "signatures": "preserved",
                       "original_functions_unchanged": unchanged,
                       "original_host_functions_changed": changed,
                       "new_functions": sorted(set(new_functions) - set(old_functions)),
                       "baseline_sha256": sha(baseline), "source_sha256": sha(target),
                       "gpu_jit": "not_run", "correctness": "not_run", "benchmark": "not_run"})
        risks = list(dict.fromkeys(row["risks"] + plan["risks"]))
        candidates.append({
            "operator": op, "candidate_id": row["candidate_id"],
            "plan_id": row["plan_id"], "base_candidate_id": row["base_candidate_id"],
            "source": str(target), "sha256": sha(target),
            "base_source": str(baseline), "base_sha256": sha(baseline),
            "changes": row["changes"], "risks": risks,
            "files_changed": [str(target.relative_to(OUT))], "patch": str(patch),
            "examples": plan["document_sources"], "fixed_configuration": plan["fixed_configuration"],
            "build_command": "/usr/bin/python3 -m py_compile " + str(target),
            "validation": {"syntax": "passed", "interface_static_check": "passed",
                           "gpu_jit": "not_run", "correctness": "not_run", "performance": "not_run"},
        })
    assert len({c["candidate_id"] for c in candidates}) == 7
    assert len({c["sha256"] for c in candidates}) == 7
    (OUT / "checks/static-checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    profiler_input = {
        "iteration": 1, "orchestrator": 2, "candidate_id_prefix": "r1_o2",
        "candidate_code_dir": str(OUT / "candidates"),
        "candidates": [{k: c[k] for k in ["operator", "candidate_id", "plan_id", "source", "sha256", "base_candidate_id"]} for c in candidates],
        "baseline_candidate_ids": audit["base_candidate_id"],
        "runner": str(EXPERIMENT / "baseline/runner.py"),
        "benchmark_command": "bash " + str(OUT / "profile.sh"),
        "benchmark_executed_by_orchestrator": False,
        "parameters": {"device": "CUDA_VISIBLE_DEVICES=0 / A100 SM80", "cpu_affinity": "0-7",
                       "OMP_NUM_THREADS": 8, "MKL_NUM_THREADS": 8, "seed": 20270102,
                       "original_warmup": 5, "additional_warmup": 20, "blocks": 3,
                       "samples_per_block": 50, "graph_batch": 100, "graph_warmup_replays": 5,
                       "require_frozen_data": True, "iteration": 1,
                       "suite_dir": str(EXPERIMENT / "baseline/source"),
                       "data_dir": str(EXPERIMENT / "baseline/data"),
                       "runtime_cache_dir": str(EXPERIMENT / "baseline/cache/flaggems"),
                       "primary_metric": "measurements.gpu_graph.median (us/call), lower is better"},
        "operator_contracts": [{k: inputs[op][k] for k in ["operator", "attributes", "correctness_constraints", "extra_validation", "data"]} for op in OPS],
        "topk_key_contract": analysis["topk_key_contract"],
        "ranking": "Only correctness-passing same-operator candidates; retain baseline noise/tie policy. No ranking or speedup claim by Orchestrator.",
    }
    report = [
        "status: ok\niteration: 1\norchestrator: 2\n",
        "七个 O2 计划均从对应 r0_baseline_<operator> 当前胜者独立实现，完整源码已落盘。三个隔离 worker 全部返回，failed_workers: []。这里的 ok 表示代码交付和静态检查完成；CUDA JIT、正确性与性能均未运行，不能据此认定可运行、提速或排名。",
        "## 输入与约束\n",
        "Analyze: `../analyze/report.md`、`../analyze/plans.json`；基线：`../../baseline/source/Operator/`。源码提交 `" + analysis["source_commit"] + "`。`input-audit.json` 记录当前胜者、环境及输入 SHA256；最终核对所有已记录文件未变化。环境为 x86_64 / 双 NVIDIA A100 80GB PCIe / SM80，Python3.10.12、torch2.14.1+cu126、Triton3.8.0、FlagGems5.5.0，使用既有依赖。",
        "PASI-603 明确覆盖 Analyze 的 candidate_id 命名：本包使用 `r1_o2_<operator>`；orchestrator=2 的七个 plan_id 与分工未改变。所有候选保留原入口及通用分支，只按受支持的 CUDA SM80 输入/输出属性分派。未读取 kope、卡片、SQLite/历史经验数据库或历史 Iteration 版本，未记录记忆；未修改基线、提交、推送或创建 PR。",
        "## candidates[]\n",
        "| candidate_id | plan_id | base_candidate_id | 完整代码 / 补丁 |\n|---|---|---|---|",
    ]
    for c in candidates:
        op = c["operator"]
        report.append(f'| {c["candidate_id"]} | {c["plan_id"]} | {c["base_candidate_id"]} | `candidates/{op}.py` / `patches/{op}.patch` |')
    for c in candidates:
        report += ["\n### " + c["candidate_id"] + "\n",
                   "改动文件：`candidates/" + c["operator"] + ".py`；SHA256：`" + c["sha256"] + "`。",
                   "改动：" + " ".join(c["changes"]),
                   "固定配置：`" + json.dumps(c["fixed_configuration"], ensure_ascii=False) + "`。",
                   "参考示例（相对仓库根）：" + "、".join("`" + x + "`" for x in c["examples"]) + "。示例用于理解模式；K3 指令与性能结论未当作 A100 证据。",
                   "语法构建命令：`" + c["build_command"] + "`。GPU 内核由既有 Triton 环境首次调用时 JIT，未执行该步骤。",
                   "风险：" + " ".join(c["risks"])]
    report += [
        "\n## 静态验证与 failed_workers[]\n",
        "7/7 完整源码通过 ast.parse 与 py_compile；所有原有函数/方法签名保留，只有获准的主机分派函数发生变更，所有原有 kernel/helper 逐字保留。conv2d backward 与 softmax backward 保留；softmax pair kernel 保持逐字相同。topk 新路径为八次核调用，对启用梯度且 requires_grad 的输入保留 torch.topk 以维护 autograd。`checks/static-checks.json` 给出逐函数检查结果。`profile.sh` 通过 bash -n。未导入候选模块、运行 GPU JIT、正确性测试或正式 benchmark。",
        "failed_workers: []。worker 的完整代码、补丁、日志与说明分别保存在 `workers/elementwise/`、`workers/linear_conv/`、`workers/selection/`。",
        "\n## profiler_input\n",
        "完整逐候选引用、SHA256、基线 ID、迭代号、输入属性和额外正确性契约在 `manifest.json.profiler_input`。执行 `bash " + str(OUT / "profile.sh") + "` 可使用原冻结数据和统一 runner 评测全部候选，结果写入本包 `profiler-results/`；本次未执行。候选 ID 将准确生成为 r1_o2_<operator>。",
        "统一参数：GPU0 串行，CPU affinity 0-7，OMP/MKL=8，seed=20270102，原预热5次+额外20次，3 blocks×50 samples，graph_batch=100，graph预热replay5次；主指标 measurements.gpu_graph.median，us/call。suite/data/runtime cache 均使用原 baseline，require-frozen-data，禁止修改原容差。",
        "Profiler 除原断言外还需执行计划中的 API/异常值检查。topk 必须核对索引唯一且在界内、values 与 gather 精确相等（NaN equal_nan）、值多重集合与 torch.topk 一致，并覆盖全重复、全 -inf、混合 NaN/inf、正负零和前10值集中单块；计时须包含八个 kernel 和全部 scratch 工作。其他算子的 out/in-place/keepdim/half_to_float/backward 与非基线 fallback 检查要求见 manifest 的 operator_contracts。",
        "共享路径供 Conductor/Profiler 在同机读取；本包未通过附件对外交付。manifest.json 是在代码、补丁、报告和检查记录全部完成之后原子发布的完成标志。",
    ]
    (OUT / "report.md").write_text("\n\n".join(report) + "\n")
    manifest = {"status": "ok", "delivery_status": "code_complete_static_checks_passed",
                "iteration": 1, "orchestrator": 2, "source_commit": analysis["source_commit"],
                "candidates": candidates, "failed_workers": [], "workers": workers,
                "validation_scope": "Python syntax and static source/API checks only; GPU JIT, correctness, performance not run.",
                "profiler_input": profiler_input, "report": str(OUT / "report.md"),
                "input_audit": str(OUT / "input-audit.json"), "static_checks": str(OUT / "checks/static-checks.json")}
    temporary = OUT / "manifest.json.tmp"
    with temporary.open("w") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, OUT / "manifest.json")
    print(json.dumps({"status": "ok", "candidates": [c["candidate_id"] for c in candidates],
                      "syntax_checks": "7/7 passed", "manifest": str(OUT / "manifest.json"),
                      "gpu_tests": "not_run"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
