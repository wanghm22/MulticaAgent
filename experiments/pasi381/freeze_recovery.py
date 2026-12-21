"""Start a separately verified correctness-recovery lineage; preserve old snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operator", choices=("aminmax", "softmax"))
    p.add_argument("--series", required=True)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    a = p.parse_args()
    if not a.series.replace("_", "").isalnum():
        raise ValueError("Invalid series")
    source, report = a.source.resolve(), a.report.resolve()
    source.relative_to(ROOT)
    report.relative_to(ROOT)
    digest = sha(source)
    data = json.loads(report.read_text())
    rows = data.get("verdicts", data.get("operators", [data]))
    if not isinstance(rows, list) or not any(v.get("operator") == a.operator and v.get("status") == "PASS" and v.get("source_sha256") == digest for v in rows):
        raise ValueError("No matching aggregate PASS for recovery source")
    dest = HERE / a.series / "round0" / "selected"
    if dest.exists():
        raise ValueError("Recovery start already frozen")
    code = dest / "Operator" / "code"
    bench = dest / "Operator" / "benchmark"
    code.mkdir(parents=True)
    bench.mkdir()
    shutil.copyfile(source, code / f"{a.operator}.py")
    shutil.copyfile(HERE / "baseline" / "Operator" / "benchmark" / f"{a.operator}_benchmark.py", bench / f"{a.operator}_benchmark.py")
    record = {"operator": a.operator, "status": "PASS", "source": str((code / f"{a.operator}.py").relative_to(ROOT)), "source_sha256": digest,
              "origin_source": str(source.relative_to(ROOT)), "correctness_report": str(report.relative_to(ROOT)), "correctness_report_sha256": sha(report),
              "supersedes_source_sha256": sha(HERE / "round0" / "selected" / "Operator" / "code" / f"{a.operator}.py")}
    manifest = {"iteration": 0, "status": "COMPLETE", "series": a.series, "operator_scope": [a.operator], "operators": {a.operator: record}}
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
