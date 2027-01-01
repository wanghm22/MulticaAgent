"""Static-only collection of completed workers; atomically publishes manifest last."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shlex
import shutil
import subprocess

OUT = Path(__file__).resolve().parent
BASE = OUT.parent.parent / "baseline"
OPS = ["abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk"]
GROUPS = {"elementwise": ["abs", "aminmax"], "linear": ["mm", "mv", "conv2d"], "selection": ["softmax", "topk"]}
CHANGED = {"abs": {"abs", "abs_"}, "aminmax": {"aminmax"}, "conv2d": {"Conv2d.forward"}, "mm": {"mm", "mm_out"}, "mv": {"mv"}, "softmax": {"softmax_out"}, "topk": {"topk"}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def definitions(tree, prefix=""):
    result = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            result[prefix + node.name] = node
        elif isinstance(node, ast.ClassDef):
            result.update(definitions(node, prefix + node.name + "."))
        elif isinstance(node, ast.If):
            result.update(definitions(node, prefix))
    return result


def dump(node):
    return ast.dump(node, include_attributes=False)


def audit(op, original, target):
    a, b = original.read_text(), target.read_text()
    assert a != b, f"Unmodified candidate: {op}"
    py_compile.compile(str(target), doraise=True)
    old, new = definitions(ast.parse(a)), definitions(ast.parse(b))
    assert old.keys() <= new.keys(), (op, "missing definition")
    for name, node in old.items():
        assert dump(node.args) == dump(new[name].args), (op, name, "signature")
        assert [dump(d) for d in node.decorator_list] == [dump(d) for d in new[name].decorator_list], (op, name, "decorators")
        if name not in CHANGED[op]:
            assert dump(node) == dump(new[name]), (op, name, "original body changed")
    if op == "conv2d":
        marker = "        # Save ORIGINAL (unpadded) tensors for backward"
        assert a.split(marker, 1)[1] == b.split(marker, 1)[1]
    return {"operator": op, "py_compile": "passed", "source_changed": True, "original_signatures_decorators": "unchanged", "original_non_dispatch_definitions": "AST identical", "allowed_dispatch_changes": sorted(CHANGED[op]), "new_definitions": sorted(new.keys() - old.keys())}


def patch_and_check(op, original, target):
    result = subprocess.run(["git", "diff", "--no-index", "--", str(original), str(target)], capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    lines = result.stdout.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            lines[i] = f"diff --git a/Operator/code/{op}.py b/Operator/code/{op}.py\n"
        elif line.startswith("--- "):
            lines[i] = f"--- a/Operator/code/{op}.py\n"
        elif line.startswith("+++ "):
            lines[i] = f"+++ b/Operator/code/{op}.py\n"
    patch = OUT / "patches" / f"{op}.patch"
    patch.write_text("".join(lines))
    checkdir = OUT / "patch_check" / op
    checkfile = checkdir / "Operator/code" / f"{op}.py"
    checkfile.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, checkfile)
    applied = subprocess.run(["patch", "--batch", "-p1", "-i", str(patch)], cwd=checkdir, capture_output=True, text=True)
    assert applied.returncode == 0, applied.stderr
    assert checkfile.read_bytes() == target.read_bytes(), f"Patch bytes differ: {op}"
    return patch


def main():
    plans_doc = json.loads((OUT.parent / "analyze/plans.json").read_text())
    plans = {p["operator"]: p for p in plans_doc["plans"] if p["orchestrator"] == 0}
    baseline = json.loads((BASE / "results.json").read_text())
    before = json.loads((OUT / "input_sha256.json").read_text())
    assert all(sha(p) == h for p, h in before.items()), "Protected inputs changed"
    candidates, workers, failed = {}, [], []
    for worker, ops in GROUPS.items():
        path = OUT / "workers" / worker / "result.json"
        result = json.loads(path.read_text())
        assert result["status"] == "ok" and {c["operator"] for c in result["candidates"]} == set(ops)
        failed.extend(result.get("failed_workers", []))
        workers.append({"worker": worker, "status": "completed", "result": str(path), "operators": ops})
        for c in result["candidates"]:
            op = c["operator"]
            assert op not in candidates
            assert c["candidate_id"] == f"r1_o0_{op}" and c["plan_id"] == plans[op]["plan_id"]
            assert c["base_candidate_id"] == baseline["winner_candidate_id"][op]
            assert sha(c["source"]) == c["sha256"], f"Stale worker hash: {op}"
            candidates[op] = dict(c)
    assert set(candidates) == set(OPS) and not failed
    (OUT / "candidates").mkdir(exist_ok=True)
    (OUT / "patches").mkdir(exist_ok=True)
    checks = []
    for op in OPS:
        c = candidates[op]
        worker_source, original = Path(c["source"]), Path(plans[op]["source"])
        target = OUT / "candidates" / f"{op}.py"
        shutil.copyfile(worker_source, target)
        checks.append(audit(op, original, target))
        patch = patch_and_check(op, original, target)
        c.update(source=str(target), source_relative=f"candidates/{op}.py", worker_source=str(worker_source), sha256=sha(target), patch=str(patch), changed_files=[f"candidates/{op}.py"], base_source=str(original), base_sha256=sha(original), fixed_configuration=plans[op]["fixed_configuration"], analyze_suggested_candidate_id=plans[op]["candidate_id"], build_command=f"/usr/bin/python3 -m py_compile {shlex.quote(str(target))}", profiler_command=f"bash {shlex.quote(str(OUT / 'run_profiler.sh'))} --ops {op}", status="ready_for_profiler", gpu_jit="not_run", correctness="not_run", performance="not_measured")
    for key in ["candidate_id", "plan_id", "sha256"]:
        assert len({c[key] for c in candidates.values()}) == 7
    subprocess.run(["bash", "-n", str(OUT / "run_profiler.sh")], check=True)
    validation = {"status": "passed_static_only", "candidates": checks, "patch_application_exact_byte_match": "7/7 passed in private copies", "protected_input_hashes": "unchanged", "duplicate_ids_plans_sources": "none", "shell_syntax": "passed", "gpu_jit": "not_run_per_task", "correctness": "not_run_per_task", "benchmark": "not_run_per_task"}
    write_json(OUT / "validation.json", validation)
    profiler = json.loads((OUT / "profiler_input.json").read_text())
    profiler["candidates"] = [{k: candidates[op][k] for k in ["operator", "candidate_id", "plan_id", "base_candidate_id", "source", "sha256"]} for op in OPS]
    profiler["run_command"] = f"bash {shlex.quote(str(OUT / 'run_profiler.sh'))}"
    profiler["static_validation"] = str(OUT / "validation.json")
    write_json(OUT / "profiler_input.json", profiler)
    report = ["status: **ok**", "", "iteration: **1**; orchestrator: **0**; candidates: **7/7**; workers: **3/3 completed**.", "", "七个完整候选均从本轮当前 winner 独立修改。status=ok 只表示实现产物齐全且静态检查通过；GPU JIT、正确性和性能尚未执行，由 Profiler 统一验证。本轮没有提速结论或正式排名。", "", f"共享产物目录：`{OUT}`。这是供 Conductor/Profiler 读取的运行环境文件，未作为附件外部交付。", "", "本机为 x86_64、双 NVIDIA A100 80GB PCIe / SM80，不是 RV/K3；未采用 ime_extension。沿用 Python 3.10.12、torch 2.14.1+cu126、Triton 3.8.0、FlagGems 5.5.0。未读取 kope、SQLite、知识卡片或历史 Iteration；未提交、推送、创建 PR 或安装依赖。", "", "候选 ID 依子任务明确要求采用 `r1_o0_<operator>`，覆盖 Analyze 的 `r1_orch0_candidate0_<operator>` 命名建议；plan_id 不变。原函数签名、装饰器和非分派函数体保留，conv2d backward 与保存上下文尾部保留。特殊视图和不受支持的布局走原 fallback。", "", "| candidate_id | plan_id | base_candidate_id | 完整代码 |", "|---|---|---|---|"]
    for op in OPS:
        c = candidates[op]
        report.append(f"| `{c['candidate_id']}` | `{c['plan_id']}` | `{c['base_candidate_id']}` | `candidates/{op}.py` |")
    report += ["", "candidates[]（完整信息及 SHA256 同见 manifest.json）：", ""]
    for op in OPS:
        c = candidates[op]
        report += [f"- **{c['candidate_id']}** — {plans[op]['title']}。改动文件：`candidates/{op}.py`；完整模块：`{c['source']}`；补丁：`patches/{op}.patch`。", f"  变更：{' '.join(c['changes'])}", f"  固定配置：`{json.dumps(c['fixed_configuration'], ensure_ascii=False)}`。", f"  示例：{', '.join('`' + r + '`' for r in c['examples'])}。只参考组织模式；未照搬 K3 限制或示例性能结论。", f"  风险：{' '.join(c['risks'])}", f"  语法构建：`{c['build_command']}`。GPU JIT/运行：`{c['profiler_command']}`（未执行）。", f"  SHA256：`{c['sha256']}`。", ""]
    report += ["failed_workers: **[]**。三个 worker 全部返回；合并审查中的 guard 收紧已完成。", "", "静态验证：七份代码 py_compile 通过；原定义签名和装饰器一致；非分派 kernel/helper AST 一致；七个补丁在私有 baseline 副本应用后逐字节复现候选；冻结源码、intro、benchmark、数据及 Analyze 输入哈希不变。详见 `validation.json`、`input_sha256.json`、`workers/*/result.json`。", "", "profiler_input：`profiler_input.json` 包含全部候选绝对路径、SHA256、baseline ID、iteration=1、原精度条件和 topk 扩展验证条件。`manifest.json` 为最后原子发布的完成标志。", "", "统一运行命令（仅供 Profiler 执行）：", "", "```bash", profiler["run_command"], "```", "", "入口定位 baseline/runner.py，固定 GPU0、CPU 0–7、OMP/MKL 8 线程、seed=20270102，读取 baseline/data 冻结输入；原预热5次、额外20次，graph batch=100，replay预热5次，3×50样本。复用本实验 FlagGems 缓存，使用候选自己的 Triton 缓存；输出 orch0/profiler_results，不覆盖 baseline。单项可附加 `--ops <operator>`。首调用完成 Triton GPU JIT，无额外 native 构建。", "", "必须执行原断言、graph/eager一致性及 API 回归；topk 额外检查有效唯一索引、精确 gather、有序值多重集合，以及全重复、全-inf、混合NaN/Inf、±0、最大值集中单块。原 benchmark 不覆盖这些全部边界，Profiler 须单独验证。主指标和噪声门槛沿用 baseline 协议，任何编译或正确性失败不能作为成功性能候选。", ""]
    (OUT / "report.md").write_text("\n".join(report))
    assert all(sha(p) == h for p, h in before.items()), "Protected inputs changed at publication"
    manifest = {"status": "ok", "iteration": 1, "orchestrator": 0, "delivery_status": "ready_for_profiler", "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "base_candidate_id": baseline["winner_candidate_id"], "candidates": [candidates[op] for op in OPS], "workers": workers, "failed_workers": failed, "validation": validation, "report": str(OUT / "report.md"), "profiler_input": str(OUT / "profiler_input.json"), "profiler_command": profiler["run_command"], "source_commit": baseline["source_commit"], "no_gpu_execution": True, "no_kope_or_history": True, "no_commit_push_pr": True}
    temp = OUT / "manifest.json.tmp"
    with temp.open("w") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, OUT / "manifest.json")
    print(json.dumps({"status": "ok", "candidates": 7, "manifest": str(OUT / "manifest.json"), "validation": "static_only", "gpu_execution": False}))


if __name__ == "__main__":
    main()
