"""Fail-closed RC1 checks. All builds and test writes use an exported Git tree."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess as sp
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W3 = Path("WAVE3B_CLOSURE_V040_20261211")
SEALED = {
    "README.md": "eba4c5f9c0a02446faa5e7257b0fc5cf8fb19efd71a15bb6cf440770d9c12757",
    "docs/mesh_target.md": "72e946e21c9915ffff8e7417bfbe102ccd1c5043a63aab8564043213d0bc8c7c",
    "docs/CAPABILITY_MATRIX.md": "1fcdbffd3ad228c1bc216e483c9da0c7314de01fa9fcc787aedbde1867cade8b",
    "apps/controllers/hall_feedback.py": "ca5e73f72d26e43702525c9820f2c5752046204dbf8525d6be73f29d99d69e9d",
    "apps/fr3_hall_grasp.py": "206f56f13c0c3fe266cf3daafe7b8431c1b23bde3c46ed9d07701603e82c59c8",
}
HISTORY = {
    "PURE_IPC_CLOSURE_20261210": (327, "61a35e095f8565fb701ce3f252d6c0e4d483c7cae8d21281fdbea396d8737889"),
    "PURE_IPC_SPEED_20261210": (252, "b8db77a5803146e7f0de7b293542ce3fc42c2777a9968551d301e9fba3de46bb"),
    "PURE_IPC_AND_CABLE_20261210": (687, "e54dd2fb3b3e863875c52d7748267d474c7e1801a6fe33a42fdf5cce44898202"),
    "PURE_IPC_YCB_CABLE_CLOSURE_20261211": (582, "3cc1544974f52624d982902fe6a8f687011aa0459d43fd514885832b43bf3d5b"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, detail):
    if not ok:
        raise RuntimeError(str(detail))


def git(*args):
    return sp.check_output(["git", *args], cwd=ROOT, text=True).strip()


def guards(history):
    for path, digest in SEALED.items():
        require(sha(ROOT / path) == digest, path)
    records = {}
    for name, (count, digest) in HISTORY.items():
        folder = history / name
        manifest = folder / "SHA256SUMS"
        require(sha(manifest) == digest, manifest)
        rows = manifest.read_text().splitlines()
        require(len(rows) == count, name)
        for line in rows:
            expected, file = line.split(None, 1)
            require(sha(folder / file) == expected, file)
        records[name] = dict(entries=count, manifest_sha256=digest, mismatches=[])
    baseline = "9b48cc5b1700d96ba30f85f5c55a4256805accf3"
    diff = git("diff", "-U0", baseline, "HEAD", "--", "cpp", "apps", "adapters")
    hits = [line for line in diff.splitlines() if line.startswith("+")
            and re.search(r"(?<![0-9A-Za-z])(23850|19875|Z4B)(?![0-9A-Za-z])", line)]
    require(not hits, hits)
    return dict(sealed=SEALED, history=records, historical_entries=sum(x[0] for x in HISTORY.values()),
                baseline=baseline, new_dimension_literals=hits)


def capture():
    """Observe every step before video decimation, including signed zero."""
    from recording import VideoTrace

    add = VideoTrace.add
    trace = []

    def observe(self, step, data, wrench, hall, *args, **kwargs):
        require(step == len(trace), step)
        trace.append((data.qpos.copy(), np.array(wrench), np.array(hall)))
        return add(self, step, data, wrench, hall, *args, **kwargs)

    VideoTrace.add = observe
    target = Path(sys.argv[2])
    sys.argv = sys.argv[3:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        if trace:
            np.savez(target, **dict(zip(("qpos", "wrench", "Hall_uT"), map(np.stack, zip(*trace)))))


def trajectory(path, name, n, commit):
    m = json.loads(path.read_bytes())
    rows = m["rows"]
    require(m["complete"] and len(rows) == n and not m.get("failure") and not m.get("error"), path)
    require(m.get("git_commit", m.get("provenance", {}).get("git_commit")) == commit, path)
    stats = {}
    if name == "banana":
        require(m["pure_ipc"]["enabled"] and m["object_manifest"]["name"] == "011_banana", path)
    elif name == "cable":
        require(m["subdivision_resolved"] == 7 and m["dual"] == 0, path)
    else:
        require(m["online"]["max_N"] == (0.001 if name == "flat" else 0.003), path)
        require(m["online"]["dh_mm"] == 0.005 and m["mesh_identity"] == "default compact_Z4B", path)
        require(m.get("slope_deg", 0) == int(name == "slope"), path)
        require(bool(m.get("analytic_slope")) == (name == "slope"), path)
        peaks = np.asarray([r["film_max_displacement_mm"] for r in rows])
        flags = np.asarray([r["cutoff_guard_per_pad"] for r in rows])
        require(peaks.shape == (n, 2) and np.isfinite(peaks).all() and np.array_equal(flags, peaks > 8), path)
        require(all(r["cutoff_guard_triggered"] == any(r["cutoff_guard_per_pad"]) for r in rows), path)
        require(m["delivered_frames"] == list(range(0, n, 20)), m["delivered_frames"])
        fields = np.array([r["Hall_224_T"] for r in rows])
        require(fields.shape == (n, 224, 3) and np.isfinite(fields).all(), path)
        require(fields.tobytes() == fields[np.arange(n) // 20 * 20].tobytes(), "unexpected Hall update")
        stats["Hall_T_sha256"] = hashlib.sha256(fields.tobytes()).hexdigest()
        stats["D2"] = dict(checked=n, triggered=int(flags.any(1).sum()), peak_mm=float(peaks.max()))
    cpu = [z for row in rows for z in row.get("independent_cpu", [])]
    require(len(cpu) == (6 if name == "cable" else 4), (path, len(cpu)))
    for z in cpu:
        require(z.get("cpu_pass", z.get("online_pass")), z)
    errors = [z.get("wrench_delta_N", z.get("published_force_diff_N")) for z in cpu]
    require(all(0 <= e <= 1e-9 for e in errors), errors)
    t = np.array([r["wall_ms"] for r in rows])
    require(np.isfinite(t).all() and (t > 0).all(), path)
    return dict(source=str(path), sha256=sha(path), git_sha=commit, frames=n, cpu_pass=len(cpu),
                cpu_max_N=max(errors), P50_ms=np.percentile(t, 50), P99_ms=np.percentile(t, 99),
                mean_ms=t.mean(), slowest_frame=int(t.argmax()), slowest_ms=t.max(),
                task_scored=False, **stats)


def compare(left, right, n):
    results = {}
    with np.load(left) as a, np.load(right) as b:
        for key in ("qpos", "wrench", "Hall_uT"):
            x, y = a[key], b[key]
            require(x.shape == y.shape and len(x) == n and x.dtype == y.dtype and x.size > 0, key)
            if key == "wrench":
                require(x.shape == (n, 2, 6) and np.any(x[:, :, :3]), "missing load")
            if key == "Hall_uT":
                require(x.size in (n * 18 * 3, n * 224 * 3), "missing chips")
            require(np.isfinite(x).all() and x.tobytes() == y.tobytes(), (left, right, key))
            results[key] = dict(shape=x.shape, dtype=str(x.dtype), equal=True, max_abs=float(abs(x-y).max()),
                                sha256=hashlib.sha256(x.tobytes()).hexdigest())
    return results


def main(out, history):
    started = time.monotonic()
    tree = out / "source"
    manifest = out / "reproduce_manifest.json"
    commit = git("rev-parse", "HEAD")
    report = dict(git_sha=commit, branch=git("branch", "--show-current"), python=sys.executable,
                  tree=git("rev-parse", "HEAD^{tree}"), history_root=str(history), passed=False,
                  physical_accuracy="未定", steps={}, smoke={}, script_sha256=sha(ROOT/"tools/reproduce_delivery.sh"),
                  helper_sha256=sha(__file__))

    @contextlib.contextmanager
    def stage(name):
        t = time.monotonic()
        print(name, flush=True)
        entry = report["steps"][name] = {"passed": False}
        try:
            yield
            entry["passed"] = True
        finally:
            entry["elapsed_s"] = time.monotonic() - t
            manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    def run(label, cmd, codes=(0,), **env):
        log = out / (label + ".log")
        with log.open("x") as stream:
            result = sp.run(cmd, cwd=tree, env={**os.environ, **env}, stdout=stream, stderr=sp.STDOUT)
        require(result.returncode in codes, (cmd, result.returncode, log))
        return result.returncode

    try:
        with stage("guards"):
            require(not git("status", "--porcelain"), "Use a clean checkout")
            require(not git("ls-files", "runs", "deliverables"), "tracked artifacts")
            report["gpu"] = sp.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                             "--format=csv,noheader"], text=True).strip()
            report.update(guards(history))
        with stage("export"):
            # freeze_case reads the actual commit and a checkout-relative CUDA runtime.
            # Fetch a single local commit into an independent repository, with no remote.
            sp.run(["git", "init", "-q", tree], check=True)
            sp.run(["git", "fetch", "-q", "--depth=1", "--no-tags", ROOT, commit], cwd=tree, check=True)
            sp.run(["git", "checkout", "-q", "--detach", commit], cwd=tree, check=True)
            require(sp.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip() == commit, commit)
            cuda = Path(shutil.which("nvcc")).parent.parent
            runtime = next(cuda / folder / "libcudart.so.12" for folder in ("lib", "lib64", "targets/x86_64-linux/lib")
                           if (cuda / folder / "libcudart.so.12").is_file())
            dst = tree / "toolchain/lib/libcudart.so.12"
            dst.parent.mkdir(parents=True)
            shutil.copyfile(runtime, dst)
            report["cuda_runtime_sha256"] = sha(dst)
            for var in list(os.environ):
                if var.startswith(("TACTILE_", "FR3_", "G1_", "CHAIN_")) or var == "DUAL_PAD":
                    del os.environ[var]
            os.environ.update(PY=sys.executable, BUILD_JOBS=os.environ.get("BUILD_JOBS", "6"))
            # Rebase only the exported XML copies. Never edit the frozen fixtures.
            local = tree / "runs"
            impact = W3 / "terrain/down_upright/walk_mode3_Z4B_calibrated_1500.json"
            static = Path("V2/B2/C2/C2/mesh_static.json")
            probe = W3 / "regression/probe_off.py"
            banana = W3 / "ycb/011_banana/manifest.json"
            require(sha(history/probe) == "b08308c003725bb7940d88c80b35fe73a937b14abef322b302d35e159182dd0d", probe)
            require(sha(history/banana) == "fec0169b148a46d40f16485c5e366f7eae7f10eb66acaee76ddb1123312cdc6b", banana)
            frame = json.loads((history/impact).read_bytes())["failed_frame"]
            hashes = json.loads((history/banana).read_bytes())["sha256"]
            files = [probe, impact, impact.with_suffix(".xml"), impact.with_name(f"{impact.stem}_failed_f{frame}.npz"),
                     W3/"geometry/slab_mm.stl", static, static.with_suffix(".xml"), static.with_name("mesh_static_f32.npz"),
                     banana, *(banana.parent/k for k in hashes if k.startswith(("coll_", "tactile_")))]
            report["fixtures"] = {}
            for file in files:
                src, dst = history/file, local/file
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                report["fixtures"][str(file)] = sha(dst)
                if file.name in hashes:
                    require(sha(dst) == hashes[file.name], file)
                if dst.suffix == ".xml":
                    import xml.etree.ElementTree as ET
                    xml = ET.parse(dst)
                    old = Path(xml.find("compiler").get("meshdir").split("/scenes/")[0])
                    for node in xml.iter():
                        for key in ("meshdir", "file"):
                            val = node.get(key)
                            if val and Path(val).is_relative_to(old):
                                node.set(key, str(tree / Path(val).relative_to(old)))
                    xml.write(dst, encoding="utf-8")
            os.environ["CUDA_PATH"] = str(Path(shutil.which("nvcc")).parent.parent)
            os.environ["TACTILE_G1_IMPACT_RECORD"] = str(local / impact)
            env = sp.check_output(["bash", "-ec", "source tools/env.sh; env -0"], cwd=tree)
            for item in env.decode().split("\0"):
                key, _, value = item.partition("=")
                if key in {"LD_LIBRARY_PATH", "PYTHONPATH", "CUPY_CACHE_DIR", "CUDA_CACHE_PATH", "TMPDIR"}:
                    os.environ[key] = value
            os.environ["PYTHONPATH"] = f"{tree}:{tree}/apps:" + os.environ["PYTHONPATH"]
            os.environ["XDG_CACHE_HOME"] = str(tree/"cache")
            build = tree / "build"
        with stage("cmake"):
            run("build", ["bash", "apps/build.sh"])
            libs = [build / f"lib{x}.so" for x in ("tactile_sim", "tactile_mujoco", "mesh_audit_cpu")]
            report["libraries"] = {x.name: sha(x) for x in libs}
            commands = build / "compile_commands.json"
            require(json.loads(commands.read_bytes()), commands)
            report["compile_commands_sha256"] = sha(commands)
            report["fast_math_hits"] = sum(p.read_text().count("--use_fast_math") for p in (commands, out/"build.log"))
            require(not report["fast_math_hits"], "fast math")
        with stage("ctest"):
            run("ctest", ["ctest", "--test-dir", build, "--output-on-failure"])
            require("100% tests passed, 0 tests failed out of 16" in (out/"ctest.log").read_text(), "ctest count")
            report["ctest_passed"] = 16
        with stage("pytest"):
            run("pytest", [sys.executable, "-m", "pytest", "-q"])
            log = (out / "pytest.log").read_text()
            count = re.search(r"(\d+) passed", log)
            require(count and int(count[1]) >= 96 and not re.search(r"\d+ (failed|errors?|skipped|xfailed)", log), "pytest")
            report["pytest_passed"] = int(count[1])
        with stage("Pure OFF"):
            (out/"regression").mkdir()
            run("off", [sys.executable, local/probe, build, "final"], R=str(out), PROBE_FP32="1",
                TACTILE_MESH_PURE_IPC="0", TACTILE_EXPERIMENTAL_MESH="1")
            ref = history / "PURE_IPC_YCB_CABLE_CLOSURE_20261211/OFF/disabled_final.npz"
            require(sha(ref) == "2478457efc6871f6b0fbac4ac1bb1ade09bb42a42cde8064025c2067a87c46a8", ref)
            with np.load(ref) as a, np.load(out/"regression/disabled_final.npz") as b:
                require(len(a.files) == 4 and set(a.files) == set(b.files), "OFF keys")
                report["pure_off"] = {k: a[k].shape == b[k].shape and a[k].dtype == b[k].dtype
                                      and a[k].tobytes() == b[k].tobytes() for k in a}
                require(all(report["pure_off"].values()), "Pure OFF")
        for name in ("banana", "flat", "slope", "cable"):
            with stage(name):
                stats = report["smoke"][name] = {"runs": []}
                traces = []
                n = 600 if name == "cable" else 64
                for rep in (1, 2):
                    label = name + str(rep)
                    dest = out / label
                    dest.mkdir()
                    if name == "banana":
                        args = ["apps/fr3_grasp.py", "smoke", str(n), "--object-manifest", local/banana,
                                "--output", dest, "--tag", "011_banana"]
                        pattern = "smoke_*011_banana.json"
                    elif name == "cable":
                        args = ["apps/fr3_cable.py", "24", "--scenario", "wind", "--dt-ms", ".5",
                                "--duration-s", ".30", "--cable-material", "real_copper_pvc",
                                "--cable-variant", "mid", "--tag", "probe"]
                        pattern = "probe_24_dual0.json"
                    else:
                        args = ["apps/g1_walk.py", "walk", str(n), "--output", dest, "--solver-tolerance",
                                ".001" if name == "flat" else ".003"]
                        if name == "slope":
                            args += ["--analytic-slope", "--slope-deg", "1"]
                        pattern = "walk_*64.json"
                    traces.append(dest / "every_step.npz")
                    # Grasp and winding scores need longer windows. Require all
                    # accepted steps and CPU checks even when the task returns 2.
                    rc = run(label, [sys.executable, "tools/reproduce_delivery.py", "--capture", traces[-1], *args],
                             (0, 2) if name in ("banana", "cable") else (0,), TACTILE_OUTPUT=str(dest))
                    path, = dest.glob(pattern)
                    stats["runs"].append(dict(rc=rc, **trajectory(path, name, n, commit)))
                stats["delta"] = compare(*traces, n)
                if name in ("flat", "slope"):
                    require(stats["runs"][0]["Hall_T_sha256"] == stats["runs"][1]["Hall_T_sha256"], name)
        with stage("final"):
            require(git("rev-parse", "HEAD") == commit and not git("status", "--porcelain"), "checkout changed")
            require(all(sha(ROOT / p) == h for p, h in SEALED.items()), "seal drift")
        report["passed"] = True
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - started
        manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        with (out / "SHA256SUMS").open("x") as f:
            for p in sorted(out.rglob("*")):
                if p.is_file() and not p.is_symlink() and ".git" not in p.parts and p != out/"SHA256SUMS":
                    print(sha(p), " " + str(p.relative_to(out)), file=f)
    print("PASS", manifest)


if __name__ == "__main__":
    if sys.argv[1] == "--capture":
        capture()
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
