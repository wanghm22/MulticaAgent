"""Foreground one-shot promotion of fully published passing phase reports."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = ("abs", "topk", "mv", "mm", "conv2d")


def read_if_ready(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def command(args):
    result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main():
    actions, failures = [], []
    for op in ("aminmax", "softmax"):
        series = f"{op}_recovery"
        for n in (1, 2, 3):
            folder = HERE / series
            selected = folder / f"round{n}/selected/manifest.json"
            if selected.exists():
                continue
            report = folder / f"round{n}_report.json"
            data = read_if_ready(report)
            if data is None:
                break
            rows = data.get("verdicts", [])
            if len(rows) != 2 or {r.get("role") for r in rows} != {"incumbent", "candidate"} or any(r.get("operator") != op or r.get("status") != "PASS" for r in rows):
                failures.append({"operator": op, "round": n, "report": str(report.relative_to(ROOT)), "statuses": [r.get("status") for r in rows]})
                break
            command([str(HERE / "merge_round.py"), str(n), str(report), "--series", series, "--expected-operators", op])
            result = command([str(HERE / "select_round.py"), str(folder / f"round{n}_selection_input.json"), "--series", series, "--expected-operators", op, "--operators", op])
            actions.append({"operator": op, "round": n, "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(), "choice": result[op]})
    report = HERE / "round3_topk_report.json"
    data = read_if_ready(report)
    manifest = read_if_ready(HERE / "round3/selected/manifest.json")
    if data is not None and (manifest is None or "topk" not in manifest["operators"]):
        rows = data.get("verdicts", [])
        if len(rows) == 2 and all(r.get("operator") == "topk" and r.get("status") == "PASS" for r in rows):
            command([str(HERE / "merge_round.py"), "3", str(HERE / "round3_partial4_report.json"), str(HERE / "round3_abs_report.json"), str(report), "--expected-operators", *MAIN])
            result = command([str(HERE / "select_round.py"), str(HERE / "round3_selection_input.json"), "--operators", "topk", "--expected-operators", *MAIN])
            actions.append({"operator": "topk", "round": 3, "choice": result["topk"]})
        else:
            failures.append({"operator": "topk", "round": 3, "statuses": [r.get("status") for r in rows]})
    payload = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "promotions": actions, "failed_or_incomplete_reports": failures}
    with (HERE / "selection_activity.jsonl").open("a") as output:
        output.write(json.dumps(payload, ensure_ascii=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
