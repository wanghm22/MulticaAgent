"""Check provenance, Python syntax, API signatures and preserved fallback code.

This does not import candidates, compile Triton, execute kernels or benchmark.
"""
import ast
import hashlib
import json
from pathlib import Path
import py_compile

HERE = Path(__file__).resolve().parent
GROUPS = {
    "abs": "elementwise", "aminmax": "elementwise",
    "conv2d": "linear", "mm": "linear", "mv": "linear",
    "softmax": "selection", "topk": "selection",
}
EXPECTED_UNCHANGED = {
    "abs": ["abs_func", "_abs_cuda_flat_kernel", "_use_cuda_flat", "abs", "abs_"],
    "aminmax": ["_aminmax_bm16_kernel", "_use_bm16", "_min_propagate_nan", "_max_propagate_nan"],
    "conv2d": ["conv2d_output_size", "conv2d_forward_kernel", "conv2d_backward_kernel_weight", "_conv2d_patch_gemm_kernel", "conv2d"],
    "mm": ["mm_kernel_general", "mm_kernel_syrk", "general_mm", "mm", "mm_out", "router_gemm", "_mm_o0_smalltile_scenario"],
    "mv": ["mv_kernel", "_mv_o0_row_kernel", "_mv_o0_row_scenario"],
    "softmax": ["softmax_kernel_non_inner", "softmax_kernel_inner_two_pass", "softmax_kernel_inner_rowbatch_stream", "softmax_backward_kernel_non_inner", "softmax_backward_kernel_inner", "softmax", "softmax_backward", "softmax_backward_out"],
    "topk": [],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definitions(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[node.name + "." + method.name] = method
    return result


def run():
    plans = json.loads((HERE / "released_input/plans.json").read_text())
    selected = {p["operator"]: p for p in plans["plans"] if p["orchestrator"] == 0}
    release = json.loads((HERE / "released_input/released.json").read_text())
    for name, suffix in (("plans", ".json"), ("report", ".md")):
        assert digest(HERE / "released_input" / (name + suffix)) == release[name + "_sha256"]
        assert digest(HERE.parent / "analyze" / (name + suffix)) == release[name + "_sha256"]
    rows = []
    for op, group in GROUPS.items():
        source = HERE / "candidates" / (op + ".py")
        base = HERE / "workers" / group / "input" / (op + ".py")
        plan = selected[op]
        assert digest(base) == plan["source_sha256"], op
        assert digest(Path(plan["source"])) == plan["source_sha256"], op
        before, after = ast.parse(base.read_text()), ast.parse(source.read_text())
        assert ast.dump(before) != ast.dump(after), "No actual AST change: " + op
        old, new = definitions(before), definitions(after)
        signatures = {}
        for name, node in old.items():
            if name.startswith("_"):
                continue
            assert name in new, (op, "missing API", name)
            assert ast.dump(node.args) == ast.dump(new[name].args), (op, "signature", name)
            signatures[name] = ast.unparse(node.args)
        preserved = list(EXPECTED_UNCHANGED[op])
        if op == "conv2d":
            preserved.append("Conv2d.backward")
        for name in preserved:
            assert ast.dump(old[name]) == ast.dump(new[name]), (op, "unexpected change", name)
        compiled = HERE / "syntax_cache" / (op + ".pyc")
        compiled.parent.mkdir(exist_ok=True)
        py_compile.compile(str(source), cfile=str(compiled), doraise=True)
        rows.append({
            "operator": op, "candidate_id": plan["candidate_id"],
            "plan_id": plan["plan_id"], "base_candidate_id": plan["base_candidate_id"],
            "source": str(source), "sha256": digest(source),
            "base_sha256": digest(base), "syntax": "passed",
            "real_ast_change": True, "public_signatures": signatures,
            "unchanged_definitions": preserved,
            "triton_jit": "not_run", "gpu_correctness": "not_run", "benchmark": "not_run",
        })
    assert len({r["sha256"] for r in rows}) == len(rows)
    result = {"status": "passed_static_checks_only", "iteration": 3, "orchestrator": 0, "candidates": rows}
    (HERE / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for row in rows:
        print(row["candidate_id"], row["sha256"], "syntax/API/provenance: passed; GPU: not_run")


if __name__ == "__main__":
    run()
