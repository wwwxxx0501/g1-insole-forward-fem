"""Count FP64 machine instructions per sm_86 function without storing the entire disassembly."""
from collections import Counter
from pathlib import Path
import json, re, subprocess, os, shutil
root=Path.cwd()
tool=shutil.which('cuobjdump')
if not tool:raise SystemExit('Install CUDA cuobjdump or add it to PATH')
bin_dir=Path(tool).parent
env=dict(os.environ,PATH=str(bin_dir)+':'+os.environ['PATH'])
rows={}
for library in ('libtactile_sim.so','libtactile_mujoco.so'):
    proc=subprocess.Popen([str(bin_dir/'cuobjdump'),'--dump-sass',str(root/'build'/library)],stdout=subprocess.PIPE,text=True,env=env)
    counts=None
    for line in proc.stdout:
        if 'Function :' in line:
            name=line.split('Function :',1)[1].strip()
            counts=rows.setdefault(library+'/'+name,Counter())
        elif counts is not None:
            op=re.search(r'/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?(D(?:FMA|ADD|MUL|SETP|MNMX))\b',line)
            if op:counts[op[1]]+=1
    if proc.wait():raise RuntimeError(library)
if not any(rows.values()):raise RuntimeError('empty FP64 instruction audit')
dest=Path(os.environ['TACTILE_OUTPUT'])/'sass.json'
dest.write_text(json.dumps(dict(sorted(rows.items())),indent=2))
