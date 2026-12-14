"""CTest driver: execute CUDA/analytic probe then independently test eigenvalues."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
subprocess.run([sys.argv[1]],check=True)
a=json.loads(Path('mesh_exact_math_matrices.json').read_text());minimum=min(float(np.linalg.eigvalsh(np.asarray(x)).min()) for x in a)
print('Independent NumPy eigvalsh:',len(a),'projected primitive Hessians; min eigenvalue =',minimum,flush=True)
if minimum < -1e-12:raise SystemExit('Projected Hessian violated strict PSD tolerance')
