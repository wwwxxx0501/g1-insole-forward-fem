"""Freeze a recorded application binding plus the current checkout and GPU stack."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps"))
from gpu_selection import gpu_uuid


def source_revision():
    # A release archive may be unpacked inside an unrelated checkout.
    if (ROOT / '.git').exists():
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    revision = (ROOT / 'SOURCE_COMMIT').read_text().strip()
    if not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError('Missing release commit in SOURCE_COMMIT')
    return revision


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def cuda_version(lib, symbol):
    version = ct.c_int()
    if getattr(ct.CDLL(str(lib)), symbol)(ct.byref(version)):
        raise RuntimeError(symbol)
    return version.value


def freeze(record, launch, assets):
    data = json.loads(record.read_text())
    bound = {key: data[key] for key in (
        'online', 'solver_options', 'backend_environment_effective', 'backend_environment',
        'physics', 'mode', 'provenance', 'pure_ipc', 'exact_ipc', 'object_manifest',
        'controller', 'mesh_geometry', 'subdivision_requested', 'subdivision_resolved',
        'subdivision_source') if key in data}
    if not (bound.get('online') or bound.get('solver_options')):
        raise ValueError('missing actual application binding')
    argv = json.loads(launch.read_text())['command']
    if not isinstance(argv, list) or not argv:
        raise ValueError('expected a nonempty launch command')
    paths = list(assets) + [ROOT/'configs/calibrated_shared_material.json']
    paths.extend(Path(data[k]) for k in ('policy', 'mesh_file', 'source') if data.get(k))
    mesh = (bound.get('online') or bound['solver_options']).get('mesh')
    if mesh:
        paths.append(ROOT/mesh)
    if data.get('mesh_sha256') and sha(Path(data['mesh_file'])) != data['mesh_sha256']:
        raise ValueError('recorded mesh hash mismatch')
    files = {str(p): sha(p) for item in paths
             for p in (sorted(item.rglob('*')) if item.is_dir() else [item]) if not p.is_dir()}
    binaries = {name: sha(ROOT/name) for name in (
        'build/libtactile_mujoco.so', 'build/libtactile_sim.so')}
    return dict(git_head=source_revision(),
                recorded_git=data.get('git_commit') or bound.get('provenance', {}).get('git_commit'),
                binaries=binaries, python=sys.version, executable=sys.executable,
                gpu=subprocess.check_output(['nvidia-smi', '-i', gpu_uuid(), '--query-gpu=name,uuid,driver_version',
                                             '--format=csv,noheader'], text=True).splitlines(),
                cuda_driver=cuda_version('libcuda.so.1', 'cuDriverGetVersion'),
                cuda_runtime=cuda_version(ROOT/'build/libtactile_sim.so', 'cudaRuntimeGetVersion'),
                default_runtime_text=(ROOT/'configs/default_runtime.json').read_text(),
                argv=argv, bound=bound, assets=files, record=str(record), launch=str(launch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', required=True, type=Path)
    parser.add_argument('--launch', required=True, type=Path)
    parser.add_argument('--asset', action='append', required=True, type=Path)
    parser.add_argument('--out', default=Path('case.json'), type=Path)
    args = parser.parse_args()
    case = freeze(args.record, args.launch, args.asset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        json.dump(case, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
