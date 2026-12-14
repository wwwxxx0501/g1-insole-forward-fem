import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_renamed_cable_preflight(tmp_path):
    apps = tmp_path/'apps'
    apps.mkdir()
    for name in ('configs', 'profiles', 'adapters', 'scenes', 'build'):
        (tmp_path/name).symlink_to(ROOT/name, target_is_directory=True)
    for i, (name, legacy, expected) in enumerate([
            ('fr3_cable.py', '0', 7), ('renamed_chain.py', '0', 7),
            ('renamed_chain.py', '1', 8), ('fr3_cable.py', '1', 7)]):
        script = apps/name
        shutil.copyfile(ROOT/'apps/fr3_cable.py', script)
        env = dict(os.environ, TACTILE_OUTPUT=str(tmp_path), TACTILE_CABLE_PREFLIGHT_ONLY='1',
                   PYTHONPATH=str(ROOT/'apps') + os.pathsep + os.getenv('PYTHONPATH', ''),
                   TACTILE_CABLE_SUBDIV_LEGACY=legacy)
        subprocess.run([sys.executable, script, '24', '--scenario', 'wind', '--tag', str(i)],
                       env=env, check=True)
        obj = json.loads(next(tmp_path.glob(f'{i}_*.preflight.json')).read_text())
        assert obj['subdivision_requested'] == 8
        assert obj['subdivision_resolved'] == expected
        assert obj['subdivision_source'].endswith('.chain' if expected == 8 else '.box')
