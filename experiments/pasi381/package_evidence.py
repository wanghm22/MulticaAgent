"""Package source, reports and text diagnostics without caches or runtime state."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPS = ("abs", "aminmax", "topk", "softmax", "mv", "mm", "conv2d")
TEXT = {".py", ".md", ".json", ".log", ".txt", ".csv", ".sh", ".ttir", ".llir", ".mlir", ".ttgir", ".source", ".linalgdir"}
PRIVATE = {"activity.jsonl", "orchestration_state.json", "RESUME.md"}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect():
    paths = []
    for path in HERE.rglob("*"):
        relative = path.relative_to(HERE)
        if not path.is_file() or path.is_symlink() or any(p in {"deliverables", "__pycache__", "triton_cache", ".git"} for p in relative.parts):
            continue
        if path.name in PRIVATE or "run_messages" in path.name or "issue_context" in path.name:
            continue
        if path.suffix in TEXT or path.name == "selection_activity.jsonl":
            paths.append(path)
    for op in OPS:
        paths += [ROOT / "Operator/code" / f"{op}.py", ROOT / "Operator/benchmark" / f"{op}_benchmark.py"]
    return sorted(set(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    paths = collect()
    if args.inventory_only:
        sizes = Counter()
        for path in paths:
            sizes[path.suffix] += path.stat().st_size
        print(json.dumps({"files": len(paths), "total_bytes": sum(sizes.values()), "bytes_by_extension": sizes}, indent=2))
        return
    final = json.loads((HERE / "final_report.json").read_text())
    rows = final.get("operators", final.get("verdicts", []))
    if isinstance(rows, dict):
        rows = list(rows.values())
    if len(rows) != 7 or {v.get("operator") for v in rows} != set(OPS) or any(v.get("status") != "PASS" for v in rows):
        raise ValueError("Seven final aggregate PASS verdicts required before packaging")
    records = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths]
    manifest = {"scope": "Seven final sources, original benchmarks, full experiment snapshots/reports/text diagnostics; caches/binaries/runtime control omitted", "files": records}
    out = HERE / "deliverables"
    out.mkdir(exist_ok=True)
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    (out / "payload_manifest.json").write_bytes(payload)
    archive = out / "pasi381-source-evidence.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=9) as tar:
        for path in paths:
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        info = tarfile.TarInfo("experiments/pasi381/payload_manifest.json")
        info.size = len(payload)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(payload))
    summary = {"archive": archive.name, "sha256": sha(archive), "bytes": archive.stat().st_size, "payload_files": len(paths)}
    (out / "artifact_info.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
