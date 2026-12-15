"""Bounded physical timestep recovery for a free FR3 mesh lift, with an audit per attempt."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RETRYABLE = {2, 5, 6, 7, 8}  # infeasible, linear defect, equilibrium, solver budgets


def inspect_attempt(dest, name, rc, duration_ms, split):
    report = dest / (name + '.json')
    result = dict(dt_ms=1/split, rc=rc, directory=dest.name)
    if rc < 0 and (dest / (name + '.timeout.json')).exists():
        return dict(result, outcome='step_timeout')
    # A poisoned CUDA context or invalid input is not a timestep rejection.
    if rc not in (0, 2):
        log = dest/'run.log'
        if log.exists():
            with log.open('rb') as f:
                excerpt = f.read(16384)
            if b'cudaErrorIllegalAddress' in excerpt or b'an illegal memory access' in excerpt:
                return dict(result, outcome='cuda_illegal_address')
        return dict(result, outcome='process_error')
    if not report.exists():
        return dict(result, outcome='process_error')
    diag = json.loads(report.read_text())
    rows = diag.get('rows', [])
    failure = diag.get('failure') or {}
    result.update(accepted_steps=len(rows), failure=failure, error=diag.get('error'),
                  action_pass=diag.get('action_pass'), physical_failure=diag.get('physical_failure'),
                  task_score=diag.get('task_score'))
    if not diag.get('complete'):
        if (rc == 2 and failure.get('committed') is False and failure.get('status') in RETRYABLE
                and failure.get('kind') in ('solver', 'equilibrium', 'budget')):
            return dict(result, outcome='numerical_rejection')
        return dict(result, outcome='stopped')
    if (len(rows) != duration_ms*split or diag.get('dt') != .001/split
            or not diag.get('pure_ipc', {}).get('enabled')
            or rc != (0 if diag.get('action_pass') else 2)):
        return dict(result, outcome='invalid_report')
    for i, row in enumerate(rows):
        if (any(len(row[k]) != 2 for k in ('max_N', 'min_J', 'min_d_mm', 'wrench', 'Hall_uT'))
                or any(len(pad) != 6 for pad in row['wrench'])
                or any(len(pad) != 27 for pad in row['Hall_uT'])):
            return dict(result, outcome='invalid_report', bad_step=i)
        vals = [*row['max_N'], *row['min_J'], *row['min_d_mm'],
                *(x for k in ('wrench', 'Hall_uT') for pad in row[k] for x in pad)]
        if (row['frame'] != i or not math.isclose(row['time_s'], (i+1)*.001/split, abs_tol=1.e-9)
                or not all(map(math.isfinite, vals)) or max(row['max_N']) > .001
                or min(row['min_J']) <= 0 or min(row['min_d_mm']) <= 0):
            return dict(result, outcome='invalid_report', bad_step=i)
    return dict(result, outcome='completed')


def run(manifest, output, duration_ms=1700, approach_mm_s=None, *, parallel_pads=False):
    manifest, output = manifest.resolve(strict=True), output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TACTILE_MESH_PURE_IPC='1', TACTILE_PURE_RIGID_SEED='1',
               TACTILE_SERIAL_PAD_SOLVES='0' if parallel_pads else '1')
    if parallel_pads:
        env['DUAL_PAD'] = '1'
    name = f'smoke_{duration_ms}_replay'
    attempts = []
    for split in (1, 2, 4):
        dest = output / f'split{split}'
        dest.mkdir()
        # Replay from rest. Never carry a failed state or a previous dt history across trials.
        cmd = [sys.executable, '-u', 'apps/fr3_grasp.py', 'smoke', str(duration_ms*split),
               '--dt-ms', str(1/split), '--object-manifest', str(manifest),
               '--output', str(dest), '--tag', 'replay', '--grip-x-mm', '0',
               '--payload-yaw-deg', '0', '--on-failure', 'record_and_continue']
        if approach_mm_s is not None:
            cmd.extend(['--approach-mm-s', str(approach_mm_s)])
        with (dest/'run.log').open('w') as log:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        result = inspect_attempt(dest, name, rc, duration_ms, split)
        result['command'] = cmd
        result['serial_pad_solves'] = not parallel_pads
        attempts.append(result)
        if result['outcome'] == 'completed':
            with (dest/'cpu.log').open('w') as log:
                rc = subprocess.run([sys.executable, 'apps/verification/mesh_fem_cpu.py',
                                     '--name', name, '--input', str(dest), '--tolerance', '.001'],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                result['outcome'] = 'cpu_check_failed'
        ok = result['outcome'] == 'completed'
        tmp = output/'result.tmp'
        tmp.write_text(json.dumps(dict(duration_ms=duration_ms, attempts=attempts,
                                       numerical_pass=ok, action_pass=ok and result['action_pass']),
                                  allow_nan=False, indent=2))
        tmp.replace(output/'result.json')
        print(dest.name, result['outcome'], flush=True)
        if result['outcome'] not in ('step_timeout', 'numerical_rejection'):
            break
    return (0 if result['action_pass'] else 2) if ok else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--duration-ms', type=int, default=1700)
    p.add_argument('--approach-mm-s', type=float, help='Optional per-jaw unloaded speed, held identical across all attempts')
    p.add_argument('--parallel-pads', action='store_true',
                   help='Solve both Pure IPC pads concurrently on separate CUDA streams')
    args = p.parse_args()
    if args.duration_ms < 1:
        p.error('positive duration required')
    sys.exit(run(args.manifest, args.output, args.duration_ms, args.approach_mm_s,
                 parallel_pads=args.parallel_pads))
