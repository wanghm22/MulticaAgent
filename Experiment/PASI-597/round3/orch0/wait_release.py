"""Bounded foreground release check; never edits the analysis artifacts."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ANALYZE = HERE.parent / "analyze"
deadline = time.monotonic() + 25
while not (ANALYZE / "released.json").exists() and time.monotonic() < deadline:
    time.sleep(1)
print(datetime.now(timezone.utc).isoformat(), flush=True)
if not (ANALYZE / "released.json").exists():
    print("pending_release", flush=True)
else:
    raw_release = (ANALYZE / "released.json").read_bytes()
    release = json.loads(raw_release)
    data = {name: (ANALYZE / name).read_bytes() for name in ("plans.json", "report.md")}
    for name, content in data.items():
        digest = hashlib.sha256(content).hexdigest()
        assert digest == release[name.split(".")[0] + "_sha256"], (name, digest)
    assert raw_release == (ANALYZE / "released.json").read_bytes(), "Release changed during verification"
    destination = HERE / "released_input"
    destination.mkdir(exist_ok=True)
    for name, content in data.items():
        (destination / name).write_bytes(content)
    (destination / "released.json").write_bytes(raw_release)
    print("verified_release", json.dumps(release), flush=True)
