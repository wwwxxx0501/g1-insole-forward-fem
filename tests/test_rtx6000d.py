"""No GPU needed. Check physical selection and inherited visibility restrictions."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps"))
from gpu_selection import pinned_uuid

GPU = "GPU-01234567-89ab-cdef-0123-456789abcdef"


def launch(tmp_path, index, mask=None, capability="12.0", arch="sm_120"):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in {
        "nvidia-smi": f'test "$1 $2" = "-i 3" || exit 4\necho "{GPU}, {capability}"',
        "nvcc": f'echo "{arch}"',
    }.items():
        tool = bin_dir / name
        tool.write_text("#!/bin/sh\n" + script + "\n")
        tool.chmod(0o755)
    env = dict(os.environ, TACTILE_CUDA_ROOT=str(tmp_path),
               PATH=str(bin_dir) + ":" + os.environ["PATH"], PY=sys.executable)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if mask is not None:
        env["CUDA_VISIBLE_DEVICES"] = mask
    return subprocess.run(
        ["bash", str(ROOT / "apps/rtx6000d"), index, "bash", "-c",
         'echo "$CUDA_VISIBLE_DEVICES $CUDAARCHS"'],
        capture_output=True, text=True, env=env)


@pytest.mark.parametrize("mask", [None, GPU, "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa," + GPU])
def test_pin_physical_card(tmp_path, monkeypatch, mask):
    p = launch(tmp_path, "3", mask)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == GPU + " 120"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    assert pinned_uuid() == GPU


@pytest.mark.parametrize("args", [
    ("3", ""), ("3", "0,1"), ("3", GPU[:-1] + "0"), ("3", None, "8.6"),
    ("3", None, "12.0", "sm_86"), ("2,3",), ("99",),
])
def test_reject_before_launch(tmp_path, args):
    p = launch(tmp_path, *args)
    assert p.returncode != 0 and not p.stdout
