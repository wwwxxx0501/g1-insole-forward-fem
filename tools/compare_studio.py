"""Check a v0.3.1/new crossover run. Usage in repository root:
python tools/compare_studio.py fastA oldA oldB fastB
Each runs/<name> needs the solver output plus a sibling runs/<name>.sec.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps"))
import autotune

AUDIT_FRAMES = [0, 499, 999, 1699]


def measure(tag):
    path = ROOT / "runs" / tag
    result = json.loads((path / "smoke_1700_calibrated.json").read_text())
    rows = result["rows"]
    if not (result["complete"] and result["action_pass"] and len(rows) == 1700):
        raise ValueError(f"{tag} failed lift or completion")
    h = hashlib.sha256()
    audited = []
    for index, row in enumerate(rows):
        if row["frame"] != index:
            raise ValueError(f"{tag} missing frame {index}")
        if "independent_cpu" in row:
            sides = row["independent_cpu"]
            if len(sides) != 2 or not all(side["cpu_pass"] for side in sides):
                raise ValueError(f"{tag} CPU audit failed at {index}")
            audited.append(index)
        fields = {k: v for k, v in row.items() if k not in ("wall_ms", "event_span_ms")}
        h.update(json.dumps(fields, sort_keys=True, allow_nan=False).encode())
    if audited != AUDIT_FRAMES:
        raise ValueError(f"{tag} incomplete independent audit")
    for f in sorted(path / f"smoke_1700_calibrated_f{i}.npz" for i in audited):
        with np.load(f) as z:
            for k in ("qpos", "qvel", "u"):
                h.update(z[k].tobytes())
    ms = [r["wall_ms"] for r in rows]
    return dict(physics=autotune.fingerprint(rows, "fr3"), frames_hash=h.hexdigest(),
                wall_s=float(path.with_name(tag + ".sec").read_text()),
                score=result["task_score"], mean_step_ms=float(np.mean(ms)),
                p95_ms=float(np.percentile(ms, 95)))


def compare(tags):
    if len(set(tags)) != len(tags) or not all(t.startswith(("old", "fast")) for t in tags):
        raise ValueError("Use distinct run names prefixed with old and fast")
    scores = {t: measure(t) for t in tags}
    for key in ("physics", "frames_hash"):
        if len({s[key] for s in scores.values()}) != 1:
            raise ValueError(f"{key} mismatch across runs")
    baseline = [s["wall_s"] for t, s in scores.items() if t.startswith("old")]
    tuned = [s["wall_s"] for t, s in scores.items() if t.startswith("fast")]
    if not baseline or not tuned:
        raise ValueError("Provide both old and fast runs")
    old, new = np.mean(baseline), np.mean(tuned)
    out = dict(runs=scores, baseline_s=old, tuned_s=new, drop_percent=(1-new/old)*100)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    compare(sys.argv[1:])
