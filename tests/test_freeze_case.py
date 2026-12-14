import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_repeatable_case(tmp_path):
    record = tmp_path / "record.json"
    record.write_text(json.dumps(dict(online={"max_N": .001},
                                      backend_environment_effective={"test": "yes"})))
    launch = tmp_path / "launch.json"
    launch.write_text('{"command":["apps/g1_walk.py","walk","5000"]}')
    files = [tmp_path / str(n) / "case.json" for n in range(2)]
    for path in files:
        subprocess.run([sys.executable, "tools/freeze_case.py", "--record", record,
                        "--launch", launch, "--asset", launch, "--out", path],
                       check=True, cwd=ROOT)
    assert files[0].read_bytes() == files[1].read_bytes()
    case = json.loads(files[0].read_text())
    assert case["bound"]["online"]["max_N"] == .001
    assert case["bound"]["backend_environment_effective"] == {"test": "yes"}
    assert case["argv"] == json.loads(launch.read_text())["command"]
    assert case["default_runtime_text"] == (ROOT/"configs/default_runtime.json").read_text()
    assert case["assets"][str(launch)] == hashlib.sha256(launch.read_bytes()).hexdigest()
    assert len(case["binaries"]) == 2 and case["cuda_runtime"] > 0
