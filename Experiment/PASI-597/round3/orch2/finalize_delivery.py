"""Aggregate completed workers and publish the completion manifest last."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
OPS = ("abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def collect():
    release = json.loads((ROOT / "inputs/released.json").read_text())
    analysis = json.loads((ROOT / "inputs/plans.json").read_text())
    plans = {p["operator"]: p for p in analysis["plans"] if p["orchestrator"] == 2}
    for name, suffix in (("plans", ".json"), ("report", ".md")):
        for directory in (ROOT / "inputs", ROOT.parent / "analyze"):
            assert sha(directory / (name + suffix)) == release[name + "_sha256"]
    results, failures = {}, []
    for group in ("reductions", "matmul", "selection"):
        data = json.loads((ROOT / "workers" / group / "result.json").read_text())
        failures.extend(data.get("failed_workers", []))
        for item in data["candidates"]:
            assert item["operator"] not in results
            results[item["operator"]] = dict(item, worker=group)
    assert set(results) == set(OPS)
    (ROOT / "patches").mkdir(exist_ok=True)
    candidates = []
    for op in OPS:
        item, plan = results[op], plans[op]
        for key in ("candidate_id", "plan_id", "base_candidate_id"):
            assert item[key] == plan[key]
        source = Path(item["source"]).resolve()
        assert source.is_relative_to((ROOT / "workers" / item["worker"]).resolve())
        target = ROOT / "candidates" / f"{op}.py"
        shutil.copyfile(source, target)
        baseline = ROOT / "inputs/current" / f"{op}.py"
        patch = ROOT / "patches" / f"{op}.patch"
        patch.write_text("".join(difflib.unified_diff(baseline.read_text().splitlines(True), target.read_text().splitlines(True), fromfile=f"a/{op}.py", tofile=f"b/{op}.py")))
        item.update(source=str(target), worker_source=str(source), sha256=sha(target), patch=str(patch), base_source=plan["source"], base_sha256=plan["source_sha256"], initial_baseline_id=f"r0_baseline_{op}", fixed_configuration=plan["fixed_configuration"], examples=[d["path"] for d in plan["source_documents"]], validation_status="python_syntax_and_static_audit_passed; GPU_JIT_and_correctness_not_run", measurement_status="not_run", compiler_equivalence="unknown_not_compiled")
        item.setdefault("changes", [item.get("performance_diff", ""), item.get("compatibility_diff", "")])
        item.setdefault("risks", plan["risks"])
        candidates.append(item)
    audit = subprocess.run([sys.executable, str(ROOT / "validate_sources.py")], capture_output=True, text=True)
    (ROOT / "logs/final-static-audit.stdout.log").write_text(audit.stdout)
    (ROOT / "logs/final-static-audit.stderr.log").write_text(audit.stderr)
    assert audit.returncode == 0, "static audit failed; see logs"
    return release, analysis, candidates, failures

def profiler_files(analysis, candidates):
    commands = []
    for item in candidates:
        command = ["taskset", "-c", "0-7", "/usr/bin/python3", "-u", str(REPO / "Experiment/PASI-597/round2/profile/runner.py"),
            "--candidate-id", item["candidate_id"], "--candidate-code-dir", str(ROOT / "candidates"), "--ops", item["operator"],
            "--suite-dir", str(REPO / "Experiment/PASI-597/baseline/source"), "--data-dir", str(REPO / "Experiment/PASI-597/baseline/data"),
            "--runtime-cache-dir", str(REPO / "Experiment/PASI-597/baseline/cache/flaggems"), "--require-frozen-data", "--iteration", "3", "--seed", "20270102",
            "--warmup", "20", "--samples", "50", "--blocks", "3", "--graph-batch", "100", "--output-dir", str(REPO / "Experiment/PASI-597/round3/profile/runs" / (item["candidate_id"] + "_scan1"))]
        item["syntax_command"] = shlex.join(["python3", "-m", "py_compile", item["source"]])
        item["build_command"] = shlex.join(command)
        commands.append(dict(operator=item["operator"], candidate_id=item["candidate_id"], argv=command))
    environment = dict(analysis["validation_contract"]["environment"])
    environment["TRITON_CACHE_DIR"] = str(REPO / "Experiment/PASI-597/baseline/cache/triton")
    write_json(ROOT / "profiler_input.json", dict(iteration=3, orchestrator=2, candidates=candidates,
        incumbent_manifest=str(REPO / "Experiment/PASI-597/round2/profile/winners.json"), working_directory=str(REPO), environment=environment,
        commands=commands, contract=analysis["validation_contract"], compatibility_repairs=analysis["compatibility_repairs"], new_candidate_smoke_waivers=[],
        required_probes={p["operator"]: p["validation"] for p in analysis["plans"] if p["orchestrator"] == 2},
        execution="Profiler must hold the shared GPU lock and run JIT/correctness/measurements serially in foreground. Commands are unexecuted. Repeat into separate scan2 outputs and compare with each incumbent, retaining both raw distributions."))
    env_args = ["env", "-u", "FLAGGEMS_DB_URL"] + [f"{k}={v}" for k, v in environment.items() if k != "FLAGGEMS_DB_URL"]
    script = ["#!/usr/bin/env bash", "set -euo pipefail", "# Profiler-only; first acquire the shared GPU measurement lock.", "cd " + shlex.quote(str(REPO))]
    script += [shlex.join(env_args + c["argv"]) for c in commands]
    (ROOT / "profiler_commands.sh").write_text("\n".join(script) + "\n")

def publish(release, analysis, candidates, failures):
    profiler_files(analysis, candidates)
    report = ["status: ok", "", "iteration: 3; orchestrator: 2; seven complete Python candidates.", "",
        "Conductor release hashes were verified before starting three isolated workers. All three workers returned inside this foreground run. No Kope/history access, GPU execution, commits, pushes, PRs or attachment retries.", "",
        f"plans_sha256: `{release['plans_sha256']}`; report_sha256: `{release['report_sha256']}`.", "",
        "All seven files pass Python syntax, changed executable AST, public/class signature, protected generic/backward node and incumbent-hash checks. CUDA/Triton compilation, correctness, compiler equivalence and timing remain untested and belong to Profiler. No performance improvement is claimed.", "",
        "References are shared Conductor/Profiler artifacts, not uploaded user attachments.", "",
        "|operator|candidate_id|plan_id|base_candidate_id|", "|---|---|---|---|"]
    for c in candidates:
        report.append(f"|{c['operator']}|`{c['candidate_id']}`|`{c['plan_id']}`|`{c['base_candidate_id']}`|")
    report += ["", "candidates[]:", ""]
    for c in candidates:
        report += [f"- `{c['candidate_id']}`: complete code `{c['source']}`; changed file `candidates/{c['operator']}.py`; applicable patch `{c['patch']}`.",
            f"  SHA-256: `{c['sha256']}`; base `{c['base_source']}` / `{c['base_sha256']}`.",
            "  Changes: " + json.dumps(c["changes"], ensure_ascii=False),
            "  Performance diff: " + str(c.get("performance_diff", "")),
            "  Compatibility diff: " + str(c.get("compatibility_diff", "unchanged")),
            "  Fixed configuration: `" + json.dumps(c["fixed_configuration"], ensure_ascii=False) + "`.",
            "  Examples: " + ", ".join("`" + d + "`" for d in c["examples"]) + ".",
            f"  Syntax command: `{c['syntax_command']}`. Runtime build/JIT: matching command in `profiler_commands.sh` / `profiler_input.json`; no extra C++ build.",
            "  Risks: " + json.dumps(c["risks"], ensure_ascii=False), ""]
    report += ["failed_workers[]: " + json.dumps(failures, ensure_ascii=False), "", "profiler_input:", "",
        f"- Exact source/hash/base IDs/initial baseline IDs, argv and validation contract: `{ROOT / 'profiler_input.json'}`.",
        f"- Serial commands: `{ROOT / 'profiler_commands.sh'}`; audit evidence: `{ROOT / 'logs/static-audit.json'}`.",
        "- Frozen data/seed20270102; original warmup5+extra20; graph100 calls/replay and warmup5 replays; 3 blocks × 50 samples. GPU0, CPU0–7, OMP/MKL8. Keep original assertions and smoke tests unchanged; no new-candidate legacy waiver. Use separate scan1/scan2 outputs and current incumbents under the shared GPU lock.",
        "- Include all AM-OUT-R3 out/stride/identity/guard cases, ABS offset and IEEE-special probes, MM non-symmetric target/out, Conv spatial/batch boundaries, Softmax half-row extremes/specials, and exact TopK range/unique/gather/multiset cases. Full required probes are in profiler_input.json.",
        "- Report compiler equivalence and low-confidence performance hypotheses honestly. Classify aminmax compatibility repair separately from target speed."]
    (ROOT / "report.md").write_text("\n".join(report) + "\n")
    manifest = dict(status="ok", iteration=3, orchestrator=2, release=release, candidates=candidates, failed_workers=failures,
        report=str(ROOT / "report.md"), profiler_input=str(ROOT / "profiler_input.json"), static_audit=str(ROOT / "logs/static-audit.json"),
        gpu_validation="not_run; reserved for Profiler", performance_claim="none")
    write_json(ROOT / "manifest.json.tmp", manifest)
    os.replace(ROOT / "manifest.json.tmp", ROOT / "manifest.json")
    print(json.dumps(dict(status="ok", candidates=len(candidates), manifest=str(ROOT / "manifest.json")), indent=2))

if __name__ == "__main__":
    publish(*collect())
