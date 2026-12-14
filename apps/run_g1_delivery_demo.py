"""Run the five-second G1 walking acceptance case on the production insole."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from dispatch import ROOT, run


def main():
    steps = 5000
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='directory for this walking run')
    options = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = options.output or ROOT / 'runs' / 'g1_delivery' / stamp
    args = ['apps/g1_walk.py', 'walk', str(steps), '--mode', '3', '--material',
            'calibrated', '--output', str(folder)]
    result = run(args, 'g1', folder, seconds=1500, extra={'TACTILE_CAPTURE_SKIN': '1'})
    output = folder / f'walk_mode3_Z4B_calibrated_{steps}.json'
    record = json.loads(output.read_text()) if result['returncode'] == 0 and output.exists() else {}
    row = dict(mesh_identity='default', candidate=False, requested_s=steps * .001,
               run=result, complete=record.get('complete', False),
               valid_steps=len(record.get('rows', [])), error=record.get('error'), record=str(output))
    (folder / 'queue.json').write_text(json.dumps([row], indent=2))
    print(row, flush=True)
    return 0 if row['complete'] and row['valid_steps'] == steps else 2


if __name__ == '__main__':
    raise SystemExit(main())
