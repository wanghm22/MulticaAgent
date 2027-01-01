"""Publish the completed static-only implementation handoff atomically."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import py_compile
import shlex
import shutil

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent.parent
ROOT = EXPERIMENT.parent.parent
OPS = ["abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    validation = json.loads((HERE / "validation.json").read_text())
    assert validation["status"] == "passed_static_checks_only"
    checks = {v["operator"]: v for v in validation["candidates"]}
    plans_document = json.loads((HERE / "released_input/plans.json").read_text())
    plans = {p["operator"]: p for p in plans_document["plans"] if p["orchestrator"] == 0}
    release = json.loads((HERE / "released_input/released.json").read_text())
    commands = json.loads((HERE / "profiler_commands.json").read_text())
    by_op = {}
    workers = []
    controls = []
    for group in ("elementwise", "linear", "selection"):
        output = HERE / "workers" / group / "output"
        data = json.loads((output / "result.json").read_text())
        assert data["status"] == "ok" and not data["failed_workers"], group
        workers.append({"worker": group, "status": "completed", "result": str(output / "result.json"), "report": str(output / "report.md")})
        for record in data["candidates"]:
            op = record["operator"]
            assert op not in by_op
            target = HERE / "candidates" / (op + ".py")
            plan = plans[op]
            for key in ("candidate_id", "plan_id", "base_candidate_id"):
                assert record[key] == plan[key], (op, key)
            assert sha(target) == sha(record["source"]) == record["sha256"] == checks[op]["sha256"]
            assert sha(plan["source"]) == plan["source_sha256"]
            record = dict(record)
            record.update(
                source=str(target), worker=group, base_source=plan["source"],
                base_sha256=plan["source_sha256"], fixed_configuration=plan["fixed_configuration"],
                examples=plan["source_documents"],
                build_command="python3 -m py_compile " + shlex.quote(str(target)),
                build_status="python_syntax_passed_triton_jit_not_run",
                validation_status={"python_syntax": "passed", "public_interfaces": "passed_static", "provenance": "passed", "actual_ast_change": True, "triton_jit": "not_run", "gpu_correctness": "not_run", "smoke": "not_run"},
                measurement_status="not_run", profiler_command_ref=str(HERE / "profiler_commands.json"),
            )
            by_op[op] = record
        for control in data.get("controls", []):
            control = dict(control)
            target = HERE / "controls/aminmax_repair_only.py"
            assert sha(target) == control["sha256"] == sha(control["source"])
            py_compile.compile(str(target), cfile=str(HERE / "syntax_cache/aminmax_repair_only.pyc"), doraise=True)
            control["source"] = str(target)
            control["validation_status"] = "python_syntax_passed_gpu_not_run"
            controls.append(control)
    assert set(by_op) == set(OPS)
    candidates = [by_op[op] for op in OPS]
    examples = sorted({e["path"] for p in plans.values() for e in p["source_documents"]})
    for op in OPS:
        for relative in (f"Operator/benchmark/{op}_benchmark.py", f"Experiment/PASI-597/baseline/source/Operator/benchmark/{op}_benchmark.py"):
            assert sha(ROOT / relative) == plans_document["input_sha256"][relative]
    assert sha(HERE.parent / "profile/runner.py") == sha(EXPERIMENT / "round2/profile/runner.py")
    manifest = {
        "status": "ok", "status_scope": "seven implementations delivered; static checks passed; runtime validation pending Profiler",
        "iteration": 3, "orchestrator": 0, "created_at": datetime.now(timezone.utc).isoformat(),
        "release": release, "candidates": candidates, "failed_workers": [], "workers": workers,
        "non_submission_controls": controls, "examples": examples,
        "review_fixes": ["aminmax input/out allocation alias detected before resizing; dense fallback reduction precedes output resize/copy in candidate and repair-only control"],
        "validation_report": str(HERE / "validation.json"), "report": str(HERE / "report.md"),
        "profiler_input": {
            "iteration": 3, "baseline_id": "round2 per-operator incumbent winners",
            "baseline_manifest": str(EXPERIMENT / "round2/profile/winners.json"),
            "candidates": [{k: c[k] for k in ("operator", "candidate_id", "plan_id", "base_candidate_id", "source", "sha256")} for c in candidates],
            "code_dir": str(HERE / "candidates"), "runner": str(HERE.parent / "profile/runner.py"),
            "suite": str(EXPERIMENT / "baseline/source"), "data": str(EXPERIMENT / "baseline/data"),
            "commands": str(HERE / "profiler_commands.json"), "shell_commands": str(HERE / "profiler_commands.sh"),
            "benchmark_parameters": plans_document["hardware"],
            "validation_contract": plans_document["validation_contract"],
            "additional_checks": {op: plans[op]["validation"] for op in OPS},
            "control": controls,
            "run_policy": "Profiler holds round3 GPU measurement lock and runs complete calls serially on GPU0. No new-candidate small_out waiver. Commands have not been executed.",
        },
    }
    write_json(HERE / "profiler_input.json", manifest["profiler_input"])
    lines = [
        "status: **ok**", "", "iteration: 3；orchestrator: 0；candidates: 7；failed_workers: []。", "",
        "三个隔离并行 worker 已在本次前台运行内全部返回。七份完整源码均从各自 round2 当前 winner 复制后修改；没有提交、推送或创建 PR。", "",
        "本状态表示代码交付和静态检查完成。Python 语法、公开签名、保留的 fallback/反向函数 AST、真实 AST 差异和基线 SHA-256 检查通过；没有导入候选、执行 Triton JIT、GPU 正确性测试或 benchmark。性能变化均未验证，不宣称提速。", "",
        "## 发布与基线", "",
        "已先等待 Conductor 的 released.json，并校验 plans/report 后才启动 worker。发布文件的准确副本在 released_input/。", "",
        f"- plans_sha256: `{release['plans_sha256']}`",
        f"- report_sha256: `{release['report_sha256']}`",
        f"- 当前基线：`{EXPERIMENT / 'round2/profile/winners.json'}`",
        f"- 本报告目录：`{HERE}`（仅供 Conductor/Profiler 读取的共享产物引用，不是已上传给用户的附件）。", "",
        "## candidates[]", "",
        "| operator | candidate_id | plan_id | base_candidate_id | 完整代码 |",
        "|---|---|---|---|---|",
    ]
    for c in candidates:
        lines.append(f"| {c['operator']} | `{c['candidate_id']}` | `{c['plan_id']}` | `{c['base_candidate_id']}` | `candidates/{c['operator']}.py` |")
    for c in candidates:
        lines.extend(["", f"### {c['candidate_id']}", "", f"source: `{c['source']}`", "", f"sha256: `{c['sha256']}`", "", "改动：", ""])
        lines.extend("- " + change for change in c["changes"])
        lines.extend(["", "固定配置：`" + json.dumps(c["fixed_configuration"], ensure_ascii=False) + "`。", "", "构建/语法命令：`" + c["build_command"] + "`。首次正常 GPU 调用由现有依赖触发 Triton JIT；本次未执行。", "", "风险：", ""])
        lines.extend("- " + risk for risk in c["risks"])
        lines.extend(["", "审查补丁：`" + c["patch"] + "`；完整源码是正式输入。"])
    lines.extend(["", "## aminmax 修复控制与复核", "",
        "`controls/aminmax_repair_only.py` 是同一 winner 独立生成的 AM-OUT-R3 修复控制，不计入 candidates[]，也不参与候选排名。候选的 no-out 目标核/配置保持不变，非目标 out 路径必须与该控制做完整调用对照。", "",
        "兼容性和性能补丁分别见 `workers/elementwise/output/aminmax_compatibility.patch` 与 `aminmax_performance.patch`。复核修复了输出 resize 先改变共享输入元数据的风险：先校验并检测共享存储，必要时先算 dense 临时值再 resize/copy。该处理尚待 GPU 验证。", "",
        "## 使用的示例文件", ""])
    lines.extend("- `" + e + "`" for e in examples)
    lines.extend(["", "示例仅用于理解分块、归约和布局原则；未迁移 RV/K3 指令或限制，未放宽精度条件。本机为 x86_64、双 A100；本实验禁止的 kope/卡片/SQLite/Iteration 历史实现未读取。", "",
        "## failed_workers[]", "", "`[]`。三个 worker 均已返回且输出收齐；未发生候选语法失败。审查期间发现的 aminmax 别名问题已修复。", "",
        "## profiler_input", "",
        "完整机器可读输入：`profiler_input.json`；逐算子命令：`profiler_commands.json` / `profiler_commands.sh`；静态检查：`validation.json`。命令全部未执行，并且使用与 Analyze 指定 round2 runner 字节一致的 round3 runner。", "",
        "统一参数：GPU0 A100 SM80；seed=20270102，smoke seed=20270103；原 warmup 5 + 额外 20；每次 graph replay 100 次调用、预热 replay 5；3 blocks × 50 samples=150；固定热数据、不 flush；CPU 0–7、OMP/MKL 8。保持冻结输入、原精度断言及全部 smoke；新 aminmax 的 small_out 不予豁免。", "",
        "Profiler 持本轮测量锁，逐进程串行测量完整调用，并独立复测 incumbent/候选；原 no-out 目标和 aminmax 非目标 out 对照分别报告。每项计划追加的布局、特殊值、索引、out/别名检查均列于 profiler_input.json。", "",
        "交付完成标志为最后原子写入的 `manifest.json`，内含七项完整 source/hash/base/plan、changes、risks、固定参数与验证范围。"
    ])
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    manifest["report_sha256"] = sha(HERE / "report.md")
    # This is intentionally the final artifact write: readers can now start.
    temporary = HERE / "manifest.json.tmp"
    write_json(temporary, manifest)
    with temporary.open("rb") as file:
        os.fsync(file.fileno())
    os.replace(temporary, HERE / "manifest.json")
    print("Published", HERE / "manifest.json", "seven candidates; GPU validation not run")


if __name__ == "__main__":
    main()
