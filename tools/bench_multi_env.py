"""Run independent closed-loop tasks on one NVIDIA GPU.

Source tools/env.sh with PY set. Example (choose a new output directory):
python tools/bench_multi_env.py fr3 --manifest path/to/011_banana/manifest.json \
    --counts 1 2 4 8 --warmup 160 --steps 240 --output runs/new_fr3
python tools/bench_multi_env.py g1 --counts 1 2 4 --warmup 240 --steps 260 \
    --output runs/new_g1

Each spawned worker owns the model, CUDA context and NativePair. The real
controller runs on every step. The driver replaces checked_step with Env.step
(which itself calls checked_step), omitting video and periodic audit files.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('adapters/python', 'apps', 'apps/verification', 'apps/controllers')]


class BenchmarkError(RuntimeError):
    pass


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def summary(ms, offset):
    return dict(P50_ms=np.percentile(ms, 50), P99_ms=np.percentile(ms, 99),
                mean_ms=ms.mean(), worst_frame=int(ms.argmax()) + offset,
                worst_ms=ms.max(), over2=int((ms > 2000).sum()), online_steps_s=1000 / ms.mean())


def failure_record(exc, frame):
    # A CUDA error may cause pair.close() to fail during unwinding.
    # Preserve the first rejection and the cleanup failure separately.
    chain = []
    while exc is not None and len(chain) < 8:
        entry = dict(kind=getattr(exc, 'kind', type(exc).__name__),
                     status=getattr(exc, 'status', None),
                     side=getattr(exc, 'side', None), detail=str(exc))
        chain.append(entry)
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return dict(**chain[-1], frame=frame, subsequent=chain[:-1])


def worker(args, dest, barrier):
    launched = time.perf_counter()
    dest.mkdir()
    current_frame = None
    try:
        from tactile_env import FR3TactileEnv, G1TactileEnv
        fr = args.platform == 'fr3'
        count = args.warmup + args.steps
        values = dict(qpos=[], force=[], Hall=[])
        env = None
        times = []
        residuals = []

        def drive(pair, options, frame):
            nonlocal env, current_frame
            current_frame = frame
            if env is None:
                if any(p.mesh_pure_ipc != fr for p in pair.pads):
                    raise BenchmarkError('unexpected contact backend')
                if options['max_N'] != .001 or options['dh_mm'] != .005:
                    raise BenchmarkError('unexpected physics configuration')
                cls = FR3TactileEnv if fr else G1TactileEnv
                env = cls(native_pair=pair, on_failure='raise')
                env.opts = dict(options)
                env.reset()
            if frame == args.warmup:
                barrier.wait(timeout=150)
            start = time.perf_counter()
            obs, _, stop, truncated, info = env.step()
            end = time.perf_counter()
            if stop or truncated:
                raise BenchmarkError(f'invalid step {frame}: {info}')
            times.append((start, end))
            residuals.append(info['max_N'])
            values['qpos'].append(pair.data.qpos.copy())
            values['force'].append(obs['wrench_N_Nm'])
            values['Hall'].append(obs['Hall_uT'])

        if fr:
            import fr3_grasp
            opts = fr3_grasp.parser().parse_args([
                'smoke', str(count), '--object-manifest', str(args.manifest),
                '--output', str(dest), '--tag', '011_banana', '--on-failure', 'raise'])
            result = fr3_grasp.run(opts, return_result=True, step_driver=drive)
            complete = result['complete']
        else:
            import g1_walk
            cfg = json.loads((ROOT / 'configs/default_runtime.json').read_bytes())['g1']
            opts = SimpleNamespace(output=dest, task='walk', steps=count, mode=3,
                                   grid=Path(cfg['mesh']).stem.split('_')[-1],
                                   material='calibrated', solver_tolerance=.001, mesh_override=None,
                                   capture_window=False, baseline_transport=False, force_limit=None)
            complete = g1_walk.run(opts, step_driver=drive)
        if not complete or len(times) != count:
            raise BenchmarkError(f'incomplete trajectory ({len(times)}/{count})')
        spans = np.asarray(times[args.warmup:])
        ms = np.diff(spans).ravel() * 1000
        arrays = {k: np.asarray(v) for k, v in values.items()}
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise BenchmarkError('nonfinite observation')
        np.savez(dest / 'trajectory.npz', **arrays, times=times)
        duration = time.perf_counter() - launched
        dump(dest / 'worker.json', dict(pid=os.getpid(), env=type(env).__name__,
             start=spans[0, 0], end=spans[-1, 1], seconds=duration,
             worker_steps_s=count/duration, max_N=max(residuals), **summary(ms, args.warmup),
             arrays={k: sha(x.tobytes()) for k, x in arrays.items()}))
    except BaseException as exc:
        barrier.abort()
        dump(dest / 'failure.json', failure_record(exc, current_frame))
        raise


def query(which, fields):
    from gpu_selection import gpu_uuid
    cmd = ['nvidia-smi', '-i', gpu_uuid(), '--query-' + which + '=' + fields, '--format=csv,noheader,nounits']
    lines = subprocess.check_output(cmd, text=True, timeout=5).splitlines()
    return [[float(v) for v in line.split(',')] for line in lines if line.strip()]


def host_mib(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])/1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def sample():
    total, used, gpu, mem, power, sm, clock = query(
        'gpu', 'memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem')[0]
    procs = query('compute-apps', 'pid,used_memory')
    return dict(t=time.perf_counter(), total_MiB=total, used_MiB=used, gpu_pct=gpu,
                memory_activity_pct=mem, watts=power, sm_MHz=sm, memory_MHz=clock,
                processes={int(pid): mib for pid, mib in procs})


def compare(dest, ref):
    result = {}
    with np.load(dest / 'trajectory.npz') as a, np.load(ref / 'trajectory.npz') as b:
        for key in ('qpos', 'force', 'Hall'):
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise BenchmarkError(f'incompatible array {dest}/{key}')
            mask = x.view(np.uint8) != y.view(np.uint8)
            result[key] = dict(bytes_equal=not mask.any(), unequal_bytes=int(mask.sum()),
                               abs_max=float(abs(x-y).max()),
                               first_mismatch=int(np.where(mask)[0][0]) if mask.any() else None)
    dump(dest / 'delta.json', result)
    if not all(d['bytes_equal'] for d in result.values()):
        raise BenchmarkError(f'R2 failed for {dest}')
    return result


def group(args, n, folder, predicted):
    folder.mkdir()
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(n)
    dests = [folder / f'env{i}' for i in range(n)]
    workers = [ctx.Process(target=worker, args=(args, d, barrier)) for d in dests]
    samples = []
    start = time.perf_counter()
    try:
        for p in workers:
            p.start()
        while any(p.is_alive() for p in workers):
            s = sample()
            s['host_MiB'] = {p.pid: host_mib(p.pid) for p in workers}
            samples.append(s)
            if s['total_MiB'] - s['used_MiB'] < 768:
                raise BenchmarkError('GPU reserve reached')
            if any(p.exitcode not in (0, None) for p in workers):
                raise BenchmarkError(f'worker failed in {folder}')
            time.sleep(.15)
        for p in workers:
            p.join()
            if p.exitcode:
                raise BenchmarkError(f'worker {p.pid} exited with {p.exitcode}')
        elapsed = time.perf_counter() - start
    finally:
        for p in workers:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join()
        dump(folder / 'gpu.json', samples)
    rows = []
    all_ms = []
    for d in dests:
        row = json.loads((d / 'worker.json').read_bytes())
        row['source'] = str(d / 'worker.json')
        row['delta'] = compare(d, args.output / 'N1/env0')
        row['peak_MiB'] = max(s['processes'].get(row['pid'], 0) for s in samples)
        row['host_peak_MiB'] = max(s['host_MiB'][row['pid']] for s in samples)
        if not row['peak_MiB']:
            raise BenchmarkError('missing process VRAM measurement')
        with np.load(d / 'trajectory.npz') as data:
            all_ms.append(np.diff(data['times'][args.warmup:]).ravel()*1000)
        rows.append(row)
    begin = min(r['start'] for r in rows)
    end = max(r['end'] for r in rows)
    online = [s for s in samples if begin <= s['t'] <= end]
    if not online:
        raise BenchmarkError('window shorter than GPU sample period')
    pooled = summary(np.asarray(all_ms).ravel(), 0)
    idx = pooled.pop('worst_frame')
    pooled.update(worst_env=idx // args.steps, worst_frame=idx % args.steps + args.warmup)
    out = dict(N=n, workers=rows, env_step=pooled, predicted_MiB=predicted,
               online_s=end-begin, process_s=elapsed, online_env_steps_s=n*args.steps/(end-begin),
               process_env_steps_s=n*(args.steps+args.warmup)/elapsed,
               measured_steps_per_process_s=n*args.steps/elapsed,
               peak_MiB=max(s['used_MiB'] for s in samples),
               gpu_source=str(folder/'gpu.json'), online_samples=len(online),
               **{k: float(np.mean([s[k] for s in online])) for k in
                  ('gpu_pct', 'memory_activity_pct', 'watts', 'sm_MHz', 'memory_MHz')})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('platform', choices=('fr3', 'g1'))
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--counts', nargs='+', type=int, required=True)
    ap.add_argument('--warmup', type=int, required=True)
    ap.add_argument('--steps', type=int, required=True)
    args = ap.parse_args()
    if args.counts[0] != 1 or sorted(set(args.counts)) != args.counts or min(args.steps, args.warmup) < 1:
        ap.error('start with one worker and increase counts, supply positive window lengths')
    if args.platform == 'fr3':
        if not args.manifest or json.loads(args.manifest.read_bytes())['name'] != '011_banana':
            ap.error('FR3 needs the 011_banana manifest')
    args.output.mkdir(parents=True)
    runs = []
    report = dict(platform=args.platform, warmup=args.warmup, steps=args.steps,
                  git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  binary=sha((ROOT/'build/libtactile_mujoco.so').read_bytes()),
                  command=sys.argv, physical_accuracy='未定', runs=runs,
                  dual_pad=os.getenv('DUAL_PAD'), mps_pipe=os.getenv('CUDA_MPS_PIPE_DIRECTORY'))
    per_env = host = 0
    for n in args.counts:
        initial = sample()
        predicted = initial['used_MiB'] + n * max(2048 if not per_env else 0, per_env*1.1)
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))/1024
        if predicted + 1024 > initial['total_MiB'] or n*host*1.1 + 1536 > available:
            report['memory_stop'] = dict(N=n, predicted_MiB=predicted, reserve_MiB=1024, host_available_MiB=available, host_projection_MiB=n*host*1.1,
                                         available_MiB=initial['total_MiB']-initial['used_MiB'])
            dump(args.output/'scaling.json', report)
            print(report['memory_stop'], flush=True)
            break
        print(time.ctime(), args.platform, n, 'projected MiB', predicted, flush=True)
        row = group(args, n, args.output / f'N{n}', predicted)
        per_env = max(per_env, *(r['peak_MiB'] for r in row['workers']),
                      (row['peak_MiB']-initial['used_MiB'])/n)
        host = max(host, *(r['host_peak_MiB'] for r in row['workers']))
        runs.append(row)
        row['speedup'] = row['online_env_steps_s']/runs[0]['online_env_steps_s']
        row['source'] = str(args.output/'scaling.json')
        dump(args.output/'scaling.json', report)
        print(n, row['online_env_steps_s'], row['speedup'], row['peak_MiB'], per_env, flush=True)


if __name__ == '__main__':
    main()
