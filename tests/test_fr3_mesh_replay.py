import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'apps'))
import fr3_mesh_replay as replay


def fixture(split, passed=False):
    return dict(complete=True, dt=.001/split, pure_ipc=dict(enabled=True), action_pass=passed,
                rows=[dict(frame=i, time_s=(i+1)*.001/split, max_N=[.0009]*2, min_J=[.8]*2,
                           min_d_mm=[.004]*2, wrench=[[0.]*6]*2, Hall_uT=[[0.]*27]*2)
                      for i in range(2*split)])


@pytest.mark.parametrize('parallel', [True, False])
def test_replay_preserves_time_and_stops_at_action_failure(tmp_path, monkeypatch, parallel):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    calls = []

    def simulate(cmd, **kwargs):
        if cmd[1] == 'apps/verification/mesh_fem_cpu.py':
            return SimpleNamespace(returncode=0)
        assert kwargs['env']['TACTILE_SERIAL_PAD_SOLVES'] == ('0' if parallel else '1')
        if parallel:
            assert kwargs['env']['DUAL_PAD'] == '1'
        calls.append(cmd)
        dest = Path(cmd[cmd.index('--output')+1])
        info = fixture(2) if len(calls) == 2 else dict(complete=False, action_pass=False,
                  failure=dict(kind='budget', status=7, committed=False))
        (dest / 'smoke_2_replay.json').write_text(json.dumps(info))
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(replay.subprocess, 'run', simulate)
    output = tmp_path/'results'
    assert replay.run(manifest, output, 2, approach_mm_s=32, parallel_pads=parallel) == 2
    assert all(c[c.index('--approach-mm-s')+1] == '32' for c in calls)
    assert len(calls) == 2
    assert [float(c[c.index('--dt-ms')+1])*int(c[c.index('smoke')+1]) for c in calls] == [2,2]
    assert all('--resume-pre' not in c for c in calls)
    result = json.loads((output/'result.json').read_text())
    assert all(a['serial_pad_solves'] is not parallel for a in result['attempts'])
    assert result['numerical_pass'] and not result['action_pass']
    assert [a['outcome'] for a in result['attempts']] == ['numerical_rejection', 'completed']
    with pytest.raises(FileExistsError):
        replay.run(manifest, output, 2)


@pytest.mark.parametrize('status,committed', [(12,False), (11,False), (2,True), (1,False)])
def test_do_not_mask_faults(tmp_path, status, committed):
    (tmp_path/'a.json').write_text(json.dumps(dict(complete=False,
        failure=dict(kind='solver', status=status, committed=committed))))
    assert replay.inspect_attempt(tmp_path, 'a', 2, 2, 1)['outcome'] == 'stopped'


@pytest.mark.parametrize('field,value', [('max_N',[.001001,0]), ('min_J',[0,1]),
                                         ('min_d_mm',[.1,-.01]), ('time_s',.003),
                                         ('wrench',[[float('nan')]*6]*2)])
def test_invalid_output(tmp_path, field, value):
    report = fixture(1)
    report['rows'][-1][field] = value
    (tmp_path/'a.json').write_text(json.dumps(report))
    assert replay.inspect_attempt(tmp_path, 'a', 2, 2, 1)['outcome'] == 'invalid_report'


def test_watchdog_requires_evidence(tmp_path):
    assert replay.inspect_attempt(tmp_path, 'a', -9, 2, 1)['outcome'] == 'process_error'
    (tmp_path/'a.timeout.json').write_text('{}')
    assert replay.inspect_attempt(tmp_path, 'a', -9, 2, 1)['outcome'] == 'step_timeout'


def test_device_error_is_not_a_timestep_rejection(tmp_path):
    (tmp_path/'run.log').write_text('unified.StepRejected: an illegal memory access was encountered')
    assert replay.inspect_attempt(tmp_path, 'a', 1, 2, 1)['outcome'] == 'cuda_illegal_address'


def test_missing_sensor_channels(tmp_path):
    report = fixture(1)
    report['rows'][0]['Hall_uT'] = [[], []]
    (tmp_path/'a.json').write_text(json.dumps(report))
    assert replay.inspect_attempt(tmp_path, 'a', 2, 2, 1)['outcome'] == 'invalid_report'


@pytest.mark.parametrize('prior,mesh,legacy,inside', [
    (None, True, False, '1'), ('0', True, False, '0'),
    (None, False, False, None), (None, True, True, None)])
def test_serial_only_for_pure_mesh_and_restore_after_error(monkeypatch, prior, mesh, legacy, inside):
    import os
    import fr3_grasp
    key = 'TACTILE_SERIAL_PAD_SOLVES'
    if prior is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, prior)

    def check(*args):
        assert os.getenv(key) == inside
        raise ValueError('test exit')

    monkeypatch.setattr(fr3_grasp, '_run', check)
    with pytest.raises(ValueError, match='test exit'):
        fr3_grasp.run(SimpleNamespace(object_manifest=mesh, legacy_sampled=legacy))
    assert os.getenv(key) == prior
