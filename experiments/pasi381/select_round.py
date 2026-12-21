"""Freeze each operator's measured correct winner for the next round.

Input: {iteration, scope, operators: {op: {incumbent, candidates: [...]}}}.
Each version contains source (repo-relative), source_sha256, status,
sample_mean_ms (at least three), and correctness_report (repo-relative).
Each candidate also names its incumbent_sha256; the incumbent source must
be the immediately preceding round's selected source.
The incumbent must pass. Failed candidates remain in the audit manifest.
Evidence is JSON with aggregate operator verdicts in ``verdicts`` or
``operators``. A passing benchmark nested inside a failing operator verdict
does not qualify as passing correctness evidence.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

OPS = ("abs", "aminmax", "topk", "softmax", "mv", "mm", "conv2d")
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path outside repository: {value}")
    return path


def validate(op, version):
    path = repo_path(version["source"])
    if path.name != f"{op}.py" or sha(path) != version["source_sha256"]:
        raise ValueError(f"{op}: source name/hash mismatch: {path}")
    if version["status"] != "PASS":
        return None
    evidence_path = repo_path(version["correctness_report"])
    if not evidence_path.is_file():
        raise ValueError(f"{op}: missing correctness evidence")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    verdicts = evidence.get("verdicts", evidence.get("operators", [evidence]))
    if isinstance(verdicts, dict):
        verdicts = list(verdicts.values())
    if not any(v.get("operator") == op and v.get("status") == "PASS" and
               v.get("source_sha256") == version["source_sha256"]
               for v in verdicts):
        raise ValueError(f"{op}: no matching passing aggregate verdict")
    samples = version["sample_mean_ms"]
    if len(samples) < 3 or any(not math.isfinite(x) or x <= 0 for x in samples):
        raise ValueError(f"{op}: invalid or insufficient timing samples")
    median = statistics.median(samples)
    return {"version": version, "median_ms": median,
            "relative_range": (max(samples) - min(samples)) / median}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--operators", nargs="+", choices=OPS,
                        help="Freeze completed operators independently; finish with a full report")
    parser.add_argument("--series", default="",
                        help="Independent recovery series directory, preserving earlier attempts")
    parser.add_argument("--expected-operators", nargs="+", choices=OPS, default=list(OPS),
                        help="Active operators in this series; superseded sources remain archived")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    iteration = report["iteration"]
    if args.series and (not args.series.replace("_", "").isalnum()):
        raise ValueError("Invalid series directory")
    series = HERE / args.series
    expected_ops = set(args.expected_operators)
    requested = tuple(args.operators or args.expected_operators)
    if iteration not in (1, 2, 3) or not set(requested).issubset(report["operators"]) or not set(requested) <= expected_ops:
        raise ValueError("Expected round 1/2/3 and exactly seven operators")
    selected = series / f"round{iteration}" / "selected"
    old_manifest = None
    if selected.exists():
        old_manifest = json.loads((selected / "manifest.json").read_text())
        reducing_scope = expected_ops < set(old_manifest["operators"])
        if old_manifest.get("status") != "PARTIAL" and not reducing_scope:
            raise ValueError(f"Selection already complete; refusing to overwrite {selected}")
    choices = {}
    for op in requested:
        entry = report["operators"][op]
        expected = series / f"round{iteration - 1}" / "selected" / "Operator" / "code" / f"{op}.py"
        if repo_path(entry["incumbent"]["source"]) != expected:
            raise ValueError(f"{op}: incumbent is not the preceding round's selection")
        incumbent = validate(op, entry["incumbent"])
        if incumbent is None:
            raise ValueError(f"{op}: incumbent is not verified correct")
        if not entry["candidates"]:
            raise ValueError(f"{op}: round has no evaluated candidate")
        parent_hash = entry["incumbent"]["source_sha256"]
        if any(v.get("incumbent_sha256") != parent_hash for v in entry["candidates"]):
            raise ValueError(f"{op}: candidate provenance does not match incumbent")
        if not any(v["source_sha256"] != parent_hash for v in entry["candidates"]):
            raise ValueError(f"{op}: round has no distinct candidate source")
        candidates = [validate(op, v) for v in entry["candidates"]]
        eligible = [incumbent] + [c for c in candidates if c is not None]
        fastest = min(eligible, key=lambda c: c["median_ms"])
        margin = max(0.01, (fastest["relative_range"] +
                            incumbent["relative_range"]) / 2)
        gain = 1 - fastest["median_ms"] / incumbent["median_ms"]
        winner = fastest if gain > margin else incumbent
        choices[op] = {
            "winner": winner["version"], "median_ms": winner["median_ms"],
            "measured_fastest": fastest["version"]["source"],
            "noise_margin_fraction": margin,
            "reason": "measurable improvement" if winner is not incumbent else
                      "incumbent retained; no proven faster correct candidate",
            "incumbent": entry["incumbent"], "candidates": entry["candidates"],
        }
    # Existing partial winners are immutable, even when completing the round.
    if old_manifest:
        omitted = set(old_manifest["operators"]) - expected_ops
        if omitted:
            archive = selected / ("manifest_superseded_scope_" + "_".join(sorted(omitted)) + ".json")
            if archive.exists():
                raise ValueError("Scope was already superseded; refusing ambiguous replacement")
            archive.write_text(json.dumps(old_manifest, ensure_ascii=False, indent=2) + "\n")
            old_manifest["operators"] = {op: c for op, c in old_manifest["operators"].items() if op in expected_ops}
        for op, choice in old_manifest["operators"].items():
            dest = selected / "Operator" / "code" / f"{op}.py"
            if sha(dest) != choice["winner"]["source_sha256"]:
                raise ValueError(f"{op}: previous partial winner was modified")
            if op in choices and choices[op]["winner"]["source_sha256"] != sha(dest):
                raise ValueError(f"{op}: refusing to change frozen partial winner")
        choices = {**old_manifest["operators"], **choices}
    (selected / "Operator" / "code").mkdir(parents=True, exist_ok=True)
    (selected / "Operator" / "benchmark").mkdir(exist_ok=True)
    for op, choice in choices.items():
        dest = selected / "Operator" / "code" / f"{op}.py"
        if not dest.exists():
            shutil.copyfile(repo_path(choice["winner"]["source"]), dest)
        if sha(dest) != choice["winner"]["source_sha256"]:
            raise ValueError(f"{op}: copied source hash mismatch")
        shutil.copyfile(HERE / "baseline" / "Operator" / "benchmark" /
                        f"{op}_benchmark.py",
                        selected / "Operator" / "benchmark" / f"{op}_benchmark.py")
    manifest = {"iteration": iteration, "scope": report["scope"],
                "status": "COMPLETE" if set(choices) == expected_ops else "PARTIAL",
                "operator_scope": sorted(expected_ops), "series": args.series or "main",
                "superseded_operators": sorted(set(OPS) - expected_ops) if not args.series else [],
                "missing_operators": sorted(expected_ops - set(choices)),
                "selection_report_sha256": sha(args.report), "operators": choices}
    (selected / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({op: {"source": c["winner"]["source"],
                          "median_ms": c["median_ms"], "reason": c["reason"]}
                      for op, c in choices.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
