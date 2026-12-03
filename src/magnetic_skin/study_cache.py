"""Content-addressed manifests and crash-safe artifacts for forward studies."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_npz(path, **arrays):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def prepare_manifest(directory, configuration):
    """Reject incompatible/legacy caches before writing anything to that cache.

    The caller includes all resolved geometry, solver, source and sampling
    settings. Worker count is deliberately not part of numerical identity.
    """
    directory = Path(directory)
    manifest = {'cache_schema': 1, 'configuration': configuration,
                'configuration_hash': fingerprint(configuration)}
    path = directory/'cache_manifest.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old != json.loads(canonical_json(manifest)):
            raise ValueError('incompatible dataset cache: use a new --output directory')
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError('unversioned or incomplete cache: preserve it and use a new --output directory')
    else:
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(path, manifest)
    return manifest['configuration_hash']


def load_sample(directory, stem, configuration_hash, spec):
    """A JSON commit record is valid only with its matching complete NPZ."""
    directory = Path(directory)
    path = directory/(stem+'.json')
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if (row.get('configuration_hash') != configuration_hash or
            row.get('spec_hash') != fingerprint(spec)):
        raise ValueError(f'incompatible cached sample: {path}')
    arrays = directory/(stem+'.npz')
    if not arrays.exists() or row.get('arrays_sha256') != file_digest(arrays):
        raise ValueError(f'missing or corrupt cached arrays: {arrays}')
    return row
