"""Combine independent Verifier batches without turning partial results into PASS."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPS = ("abs", "aminmax", "topk", "softmax", "mv", "mm", "conv2d")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("iteration", type=int, choices=(1, 2, 3))
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--series", default="")
    p.add_argument("--expected-operators", nargs="+", choices=OPS, default=list(OPS))
    args = p.parse_args()
    if args.series and not args.series.replace("_", "").isalnum():
        raise ValueError("Invalid series directory")
    output = HERE / args.series
    expected = set(args.expected_operators)
    destinations = {(output / f"round{args.iteration}_combined_report.json").resolve(),
                    (output / f"round{args.iteration}_selection_input.json").resolve()}
    if any(path.resolve() in destinations for path in args.reports):
        raise ValueError("Output would overwrite an input report")
    operators, verdicts, evidence = {}, [], []
    for report in args.reports:
        path = report.resolve()
        relative = str(path.relative_to(ROOT))
        data = json.loads(path.read_text())
        rows = data.get("verdicts", data.get("operators", []))
        if not isinstance(rows, list):
            raise ValueError(f"Expected flat verdict list: {relative}")
        evidence.append({"report": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        for row in rows:
            op, role = row.get("operator"), row.get("role")
            if op not in OPS or role not in ("incumbent", "candidate"):
                raise ValueError(f"Missing operator/role: {relative}")
            verdicts.append({**row, "correctness_report": relative, "active_in_series": op in expected})
            if op not in expected:
                continue
            version = {k: row[k] for k in ("source", "source_sha256", "status")}
            for key in ("sample_mean_ms", "incumbent_sha256"):
                if key in row:
                    version[key] = row[key]
            version["correctness_report"] = relative
            entry = operators.setdefault(op, {"candidates": []})
            if role == "incumbent":
                if "incumbent" in entry and entry["incumbent"]["source_sha256"] != version["source_sha256"]:
                    raise ValueError(f"Two different incumbents for {op}")
                entry["incumbent"] = version
            else:
                entry["candidates"] = [v for v in entry["candidates"] if v["source_sha256"] != version["source_sha256"]]
                entry["candidates"].append(version)
    missing = sorted(expected - set(operators))
    status = "COMPLETE" if not missing else "PARTIAL"
    scope = "K3 original workloads plus explicitly recorded supported forward regression cases; known limitations remain listed in evidence"
    combined = {"iteration": args.iteration, "status": status, "missing_operators": missing,
                "scope": scope, "series": args.series or "main", "operator_scope": sorted(expected),
                "evidence": evidence, "verdicts": verdicts}
    selection = {"iteration": args.iteration, "status": status, "scope": scope, "series": args.series or "main", "operator_scope": sorted(expected), "operators": operators}
    output.mkdir(parents=True, exist_ok=True)
    for name, value in ((f"round{args.iteration}_combined_report.json", combined),
                        (f"round{args.iteration}_selection_input.json", selection)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": status, "operators": sorted(operators), "missing_operators": missing}))


if __name__ == "__main__":
    main()
