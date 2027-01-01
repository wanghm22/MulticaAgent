"""Static source audit only: no module imports, CUDA compilation or execution."""
import ast
import difflib
import hashlib
import json
import py_compile
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent.parent
OPERATORS = ("abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signatures(tree):
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                result[node.name] = ast.dump(node.args, include_attributes=False)
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[f"{node.name}.{member.name}"] = ast.dump(
                        member.args, include_attributes=False
                    )
    return result


def main():
    winners_path = EXPERIMENT / "round1/profile/winners.json"
    winners = json.loads(winners_path.read_text())["winners"]
    logs = HERE / "validation"
    logs.mkdir(exist_ok=True)
    patches = HERE / "patches"
    patches.mkdir(exist_ok=True)
    records = []
    for operator in OPERATORS:
        base = Path(winners[operator]["selected_source"])
        source = HERE / "candidates" / f"{operator}.py"
        base_text = base.read_text()
        candidate_text = source.read_text()
        base_tree = ast.parse(base_text)
        candidate_tree = ast.parse(candidate_text)
        assert sha(base) == winners[operator]["sha256"], (operator, "base changed")
        assert ast.dump(base_tree) != ast.dump(candidate_tree), (operator, "no code change")
        old_signatures = signatures(base_tree)
        new_signatures = signatures(candidate_tree)
        for name, signature in old_signatures.items():
            assert new_signatures.get(name) == signature, (operator, name, "API changed")
        py_compile.compile(str(source), cfile=str(logs / f"{operator}.pyc"), doraise=True)
        patch = patches / f"{operator}.patch"
        diff_lines = difflib.unified_diff(
            base_text.splitlines(keepends=True),
            candidate_text.splitlines(keepends=True),
            fromfile=f"round1/profile/winners/{operator}.py",
            tofile=f"round2/orch0/candidates/{operator}.py",
        )
        patch.write_text("".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in diff_lines
        ))
        records.append({
            "operator": operator, "candidate_id": f"r2_o0_{operator}",
            "base_candidate_id": winners[operator]["candidate_id"],
            "base_sha256": sha(base), "sha256": sha(source),
            "source": str(source), "patch": str(patch),
            "python_syntax": "passed", "public_signatures": "preserved",
            "non_comment_code_change": True, "incumbent_unchanged": True,
            "gpu_compile": "not_run", "correctness": "not_run",
            "performance": "not_run",
        })
    result = {"status": "ok", "scope": "static_only", "candidates": records}
    (logs / "source_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
