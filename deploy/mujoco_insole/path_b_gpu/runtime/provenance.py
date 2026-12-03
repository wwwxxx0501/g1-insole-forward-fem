from pathlib import Path
import hashlib,json,os

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as src:
        for piece in iter(lambda:src.read(1048576),b''):h.update(piece)
    return h.hexdigest()

def record(folder,mesh,settings,plugin):
    keys=('INSOLE_ABLATION','INSOLE_ROM','INSOLE_MATERIAL_PTX','INSOLE_TRY_SUPPORT','INSOLE_REUSE_FACTOR','INSOLE_INEXACT','ROM_MIXED_HALL')
    keys=set(keys)|{k for k in os.environ if k.startswith(('INSOLE_','ROM_','G1_'))}
    flags={k:os.environ.get(k) for k in sorted(keys)}
    metadata=dict(mesh_sha256=sha(mesh),settings_sha256=sha(settings),plugin_sha256=sha(plugin),
        material_ptx_sha256=sha(flags['INSOLE_MATERIAL_PTX']) if flags['INSOLE_MATERIAL_PTX'] else None,
        rom_sha256=sha(flags['INSOLE_ROM']) if flags['INSOLE_ROM'] else None,
        amg_hierarchy_sha256=sha(flags['INSOLE_AMG_HIERARCHY']) if flags.get('INSOLE_AMG_HIERARCHY') else None,flags=flags)
    (Path(folder)/'provenance.json').write_text(json.dumps(metadata,indent=2))
