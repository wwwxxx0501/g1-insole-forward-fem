"""Identify CUDA logical device zero in nvidia-smi's physical namespace."""
from functools import lru_cache
import os
import re
import uuid


def pinned_uuid():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", visible):
        return visible


@lru_cache(maxsize=1)
def gpu_uuid():
    selected = pinned_uuid()
    if selected:
        return selected
    import cupy as cp
    props = cp.cuda.runtime.getDeviceProperties(0)
    return "GPU-" + str(uuid.UUID(bytes=bytes(props["uuid"])))
