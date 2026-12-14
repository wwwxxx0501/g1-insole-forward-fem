"""CPU checks for multi-process audit failures."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'bench_multi_env', Path(__file__).resolve().parents[1] / 'tools/bench_multi_env.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_signed_zero_is_a_regression(tmp_path):
    a, b = tmp_path / 'env0', tmp_path / 'env1'
    for path, value in ((a, 0.), (b, -0.)):
        path.mkdir()
        np.savez(path/'trajectory.npz', qpos=[[1.]], force=[[2.]], Hall=[[value]])
    with pytest.raises(bench.BenchmarkError, match='R2'):
        bench.compare(b, a)
    delta = json.loads((b/'delta.json').read_text())
    assert delta['Hall']['first_mismatch'] == 0
    assert delta['Hall']['unequal_bytes'] == 1
    assert delta['Hall']['abs_max'] == 0


def test_close_failure_retains_rejection():
    class Rejection(RuntimeError):
        status, side, kind = 7, 1, 'budget'

    try:
        try:
            raise Rejection('rejected')
        finally:
            raise RuntimeError('close')
    except RuntimeError as exc:
        d = bench.failure_record(exc, 9)
    assert (d['frame'], d['status'], d['side'], d['kind']) == (9, 7, 1, 'budget')
    assert d['subsequent'][0]['detail'] == 'close'
