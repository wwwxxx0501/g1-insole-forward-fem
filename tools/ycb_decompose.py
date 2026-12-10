"""Environment-only CoACD; never replaces the FEM original surface."""
import argparse,json,hashlib,time
from pathlib import Path
import coacd,trimesh,numpy as np
p=argparse.ArgumentParser();p.add_argument('manifest');a=p.parse_args();path=Path(a.manifest);v=json.loads(path.read_text());base=path.parent
if v['grip_width_mm']>62:raise ValueError('selected footprint too wide')
m=trimesh.load(base/v['mesh_file'],force='mesh');start=time.monotonic()
parts=coacd.run_coacd(coacd.Mesh(np.asarray(m.vertices),np.asarray(m.faces)),threshold=.08,max_convex_hull=24,preprocess_mode='off',resolution=500,mcts_nodes=10,mcts_iterations=20,mcts_max_depth=2,seed=0)
v['coacd_parts']=[]
for j,(x,f) in enumerate(parts):
 name=f'coll_{j:02}.stl';trimesh.Trimesh(x,f,process=False).export(base/name);v['coacd_parts'].append(name)
v['coacd_ms']=(time.monotonic()-start)*1000;v['coacd_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
v['sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in base.glob('*.stl')};path.write_text(json.dumps(v,indent=2));print(json.dumps(v))

