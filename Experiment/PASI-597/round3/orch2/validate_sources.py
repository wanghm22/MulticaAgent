"""Static delivery audit only. Does not import candidates or launch GPU work."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPERATORS = ("abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk")
PROTECTED = {
    "abs": ("abs_func",),
    "aminmax": ("aminmax_kernel_1", "aminmax_kernel_2", "aminmax_kernel", "aminmax_single_kernel"),
    "conv2d": ("conv2d_forward_kernel", "conv2d_backward_kernel_weight", "Conv2d.backward"),
    "mm": ("mm_kernel_general", "general_mm", "mm_kernel_syrk", "syrk_mm", "router_gemm"),
    "mv": ("mv_kernel",),
    "softmax": (
        "softmax_kernel_non_inner", "softmax_backward_kernel_non_inner",
        "softmax_backward_kernel_inner", "softmax_backward_out", "softmax_backward",
    ),
    "topk": (),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signatures(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                result[node.name] = ast.dump(node.args, include_attributes=False)
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[f"{node.name}.{method.name}"] = ast.dump(
                        method.args, include_attributes=False
                    )
    return result


def named_nodes(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[f"{node.name}.{method.name}"] = ast.dump(method, include_attributes=False)
    return result


def audit():
    preparation = json.loads((ROOT / "preparation.json").read_text())
    expected = {x["operator"]: x for x in preparation["incumbents"]}
    results = []
    for op in OPERATORS:
        base = ROOT / "inputs" / "current" / f"{op}.py"
        candidate = ROOT / "candidates" / f"{op}.py"
        entry = {"operator": op, "source": str(candidate), "checks": {}}
        checks = entry["checks"]
        checks["base_snapshot_unchanged"] = sha(base) == expected[op]["sha256"]
        checks["selected_incumbent_unchanged"] = (
            sha(Path(expected[op]["source"])) == expected[op]["sha256"]
        )
        base_tree = ast.parse(base.read_text(), filename=str(base))
        tree = ast.parse(candidate.read_text(), filename=str(candidate))
        compile(tree, str(candidate), "exec")
        checks["python_syntax"] = True
        checks["source_bytes_changed"] = candidate.read_bytes() != base.read_bytes()
        checks["executable_ast_changed"] = ast.dump(
            tree, include_attributes=False
        ) != ast.dump(base_tree, include_attributes=False)
        old_signatures, new_signatures = signatures(base_tree), signatures(tree)
        mismatches = [
            name for name, args in old_signatures.items()
            if new_signatures.get(name) != args
        ]
        checks["existing_public_and_class_signatures_preserved"] = not mismatches
        old_nodes, new_nodes = named_nodes(base_tree), named_nodes(tree)
        changed_protected = [
            name for name in PROTECTED[op]
            if old_nodes.get(name) != new_nodes.get(name)
        ]
        checks["protected_fallback_and_backward_nodes_unchanged"] = not changed_protected
        entry["changed_protected_nodes"] = changed_protected
        entry["signature_mismatches"] = mismatches
        entry["base_candidate_id"] = expected[op]["candidate_id"]
        entry["sha256"] = sha(candidate)
        entry["ok"] = all(checks.values())
        results.append(entry)
    hashes = [x["sha256"] for x in results]
    output = {
        "status": "ok" if all(x["ok"] for x in results) and len(set(hashes)) == 7 else "failed",
        "validation_scope": "Python syntax, changed executable AST, existing signatures, source provenance, distinct source hashes; no GPU compilation, correctness or timing tests.",
        "candidates": results,
    }
    (ROOT / "logs" / "static-audit.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if output["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    audit()
