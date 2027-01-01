"""Check candidate provenance before accepting a round's measurements."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
REPOSITORY = EXPERIMENT.parents[1]
OPERATORS = ("abs", "aminmax", "conv2d", "mm", "mv", "softmax", "topk")
ENTRYPOINTS = {
    "abs": ("abs", "abs_", "absolute", "absolute_"),
    "aminmax": ("aminmax",),
    "conv2d": ("conv2d",),
    "mm": ("mm", "mm_out"),
    "mv": ("mv",),
    "softmax": ("softmax", "softmax_out", "softmax_backward", "softmax_backward_out"),
    "topk": ("topk",),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def functions(path):
    tree = ast.parse(Path(path).read_text())
    return {node.name: ast.dump(node.args, include_attributes=False)
            for node in tree.body if isinstance(node, ast.FunctionDef)}


def audit(iteration):
    current = EXPERIMENT / f"round{iteration}"
    if iteration == 1:
        incumbent = {}
        for operator in OPERATORS:
            source = EXPERIMENT / "baseline/source/Operator/code" / (operator + ".py")
            incumbent[operator] = {"candidate_id": "r0_baseline_" + operator,
                                   "source": str(source), "sha256": digest(source)}
    else:
        incumbent = read(EXPERIMENT / f"round{iteration-1}/profile/winners.json")["winners"]
    assert set(incumbent) == set(OPERATORS), "Missing per-operator incumbent"
    plan_path = current / "analyze/plans.json"
    plans = read(plan_path)["plans"]
    assert len(plans) == 21, "Expected three plans per operator"
    by_id = {plan["plan_id"]: plan for plan in plans}
    assert len(by_id) == len(plans), "Duplicate plan ID"
    for plan in plans:
        base = incumbent[plan["operator"]]
        assert plan["base_candidate_id"] == base["candidate_id"], plan["plan_id"]
        assert digest(plan["source"]) == base["sha256"], "Plan uses the wrong incumbent source"

    candidates = []
    identifiers = set()
    manifests = {}
    for orchestrator in range(3):
        selected_plans = [plan for plan in plans if int(plan["orchestrator"]) == orchestrator]
        assert {plan["operator"] for plan in selected_plans} == set(OPERATORS)
        manifest_path = current / f"orch{orchestrator}/manifest.json"
        manifest = read(manifest_path)
        manifests[str(orchestrator)] = digest(manifest_path)
        assert int(manifest["iteration"]) == iteration
        assert int(manifest["orchestrator"]) == orchestrator
        rows = manifest["candidates"]
        assert set(OPERATORS) <= {row["operator"] for row in rows}
        for row in rows:
            operator = row["operator"]
            candidate_id = row["candidate_id"]
            assert candidate_id not in identifiers, "Duplicate candidate ID"
            identifiers.add(candidate_id)
            plan = by_id[row["plan_id"]]
            assert operator == plan["operator"] and int(plan["orchestrator"]) == orchestrator
            assert row["base_candidate_id"] == incumbent[operator]["candidate_id"]
            source = Path(row["source"]).resolve()
            assert source.is_relative_to(current / f"orch{orchestrator}"), source
            source_hash = digest(source)
            assert source_hash == row["sha256"], "Candidate source hash mismatch"
            assert source_hash != incumbent[operator]["sha256"], "Candidate has no source change"
            assert ast.dump(ast.parse(source.read_text()), include_attributes=False) != ast.dump(
                ast.parse(Path(plan["source"]).read_text()), include_attributes=False
            ), "Candidate has no parsed-code change"
            original_entries = functions(plan["source"])
            new_entries = functions(source)
            for name in ENTRYPOINTS[operator]:
                if name in original_entries:
                    assert new_entries.get(name) == original_entries[name], f"Changed API signature: {name}"
            candidates.append({"candidate_id": candidate_id, "operator": operator,
                               "orchestrator": orchestrator, "plan_id": row["plan_id"],
                               "base_candidate_id": row["base_candidate_id"],
                               "sha256": source_hash, "source": str(source.relative_to(REPOSITORY))})
    report = {"iteration": iteration, "status": "ok", "candidate_count": len(candidates),
              "plans_sha256": digest(plan_path), "manifest_sha256": manifests,
              "incumbent_candidate_id": {op: incumbent[op]["candidate_id"] for op in OPERATORS},
              "candidates": candidates}
    output = current / "handoff-audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "ok", "iteration": iteration, "candidate_count": len(candidates)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("iteration", type=int, choices=(1, 2, 3))
    audit(parser.parse_args().iteration)
