"""CPU-only syntax, public signature and provenance audit; never imports candidates."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = {
    "abs": ["abs", "abs_"],
    "aminmax": ["aminmax"],
    "conv2d": ["conv2d", "Conv2d.forward", "Conv2d.backward"],
    "mm": ["mm", "mm_out", "router_gemm"],
    "mv": ["mv"],
    "softmax": ["softmax", "softmax_out", "softmax_backward", "softmax_backward_out"],
    "topk": ["topk"],
}


def signatures(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = ast.dump(node.args, include_attributes=False)
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[node.name + "." + method.name] = ast.dump(method.args, include_attributes=False)
    return result


def main():
    winners = json.loads((HERE / "inputs.json").read_text())["winners"]
    records = []
    for op, exports in PUBLIC.items():
        base = Path(winners[op]["selected_source"])
        source = HERE / "candidates" / (op + ".py")
        base_bytes, candidate_bytes = base.read_bytes(), source.read_bytes()
        assert hashlib.sha256(base_bytes).hexdigest() == winners[op]["sha256"], (op, "incumbent changed")
        base_tree, tree = ast.parse(base_bytes), ast.parse(candidate_bytes)
        compile(candidate_bytes, str(source), "exec")
        base_api, api = signatures(base_tree), signatures(tree)
        for name in exports:
            assert api[name] == base_api[name], (op, name, "public signature changed")
        assert ast.dump(tree, include_attributes=False) != ast.dump(base_tree, include_attributes=False), (op, "no code change")
        records.append({"operator": op, "source": str(source), "sha256": hashlib.sha256(candidate_bytes).hexdigest(),
                        "base_candidate_id": winners[op]["candidate_id"], "base_sha256": winners[op]["sha256"],
                        "syntax": "passed", "public_signatures": "unchanged", "executable_ast_changed": True,
                        "gpu_compilation": "not_run", "correctness": "not_run", "performance": "not_run"})
    payload = {"status": "ok", "iteration": 2, "orchestrator": 2, "checks": records,
               "limits": "CPU-only static audit; does not establish CUDA/Triton JIT validity, correctness or speed."}
    (HERE / "static_checks.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("7/7 syntax, unchanged public signatures, executable AST changes and incumbent hashes passed; no GPU execution")


if __name__ == "__main__":
    main()
