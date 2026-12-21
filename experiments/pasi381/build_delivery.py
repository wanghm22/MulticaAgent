"""Validate seven active three-round lineages, then optionally install winners."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPS = ("abs", "aminmax", "topk", "softmax", "mv", "mm", "conv2d")
RECOVERY = {"aminmax": "aminmax_recovery", "softmax": "softmax_recovery"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_path(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Path outside repository")
    return path


def proof(op, record):
    path = checked_path(record["correctness_report"])
    data = read(path)
    rows = data.get("verdicts", data.get("operators", [data]))
    if isinstance(rows, dict):
        rows = list(rows.values())
    if not any(v.get("operator") == op and v.get("status") == "PASS" and v.get("source_sha256") == record["source_sha256"] for v in rows):
        raise ValueError(f"{op}: no aggregate PASS for active source")
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    rounds = [{"iteration": n, "status": "COMPLETE", "operators": {}} for n in range(4)]
    for op in OPS:
        base = HERE / RECOVERY.get(op, "")
        previous = None
        for n in range(4):
            selected = base / f"round{n}" / "selected"
            manifest = read(selected / "manifest.json")
            if n > 0 and manifest["status"] != "COMPLETE":
                raise ValueError(f"{op}: round{n} not complete")
            entry = manifest["operators"][op]
            version = entry if n == 0 else entry["winner"]
            if version["status"] != "PASS":
                raise ValueError(f"{op}: active version not PASS")
            source = selected / "Operator" / "code" / f"{op}.py"
            if sha(source) != version["source_sha256"]:
                raise ValueError(f"{op}: selected source was modified")
            evidence = proof(op, version)
            record = {"operator": op, "status": "PASS", "series": RECOVERY.get(op, "main"),
                      "source": str(source.relative_to(ROOT)), "source_sha256": sha(source),
                      "correctness_evidence": evidence}
            if n:
                incumbent = entry["incumbent"]
                if incumbent["status"] != "PASS" or incumbent["source_sha256"] != previous:
                    raise ValueError(f"{op}: incorrect starting parent for round{n}")
                proof(op, incumbent)
                if not entry["candidates"] or any(c["incumbent_sha256"] != previous for c in entry["candidates"]):
                    raise ValueError(f"{op}: candidate provenance mismatch")
                for candidate in entry["candidates"]:
                    if sha(checked_path(candidate["source"])) != candidate["source_sha256"]:
                        raise ValueError(f"{op}: candidate source modified")
                    if candidate["status"] == "PASS":
                        proof(op, candidate)
                record.update(incumbent_sha256=previous, incumbent_median_ms=statistics.median(incumbent["sample_mean_ms"]),
                              median_ms=entry["median_ms"], selection_reason=entry["reason"],
                              noise_margin_fraction=entry["noise_margin_fraction"], candidates=entry["candidates"],
                              selection_manifest=str((selected / "manifest.json").relative_to(ROOT)),
                              selection_manifest_sha256=sha(selected / "manifest.json"))
            rounds[n]["operators"][op] = record
            previous = record["source_sha256"]
    # All seven complete lineages validate before any output or formal mutation.
    for report in rounds:
        (HERE / f"delivery_round{report['iteration']}_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.install:
        for op, record in rounds[3]["operators"].items():
            dest = ROOT / "Operator" / "code" / f"{op}.py"
            shutil.copyfile(checked_path(record["source"]), dest)
            if sha(dest) != record["source_sha256"]:
                raise ValueError(f"{op}: final install hash mismatch")
    print(json.dumps({op: {"sha256": r["source_sha256"], "median_ms": r["median_ms"]} for op, r in rounds[3]["operators"].items()}, indent=2))


if __name__ == "__main__":
    main()
