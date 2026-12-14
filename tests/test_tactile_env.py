"""Five-step interface smokes. These are not free-grasp or walking acceptance tests."""
from pathlib import Path
import os,sys,json,unittest,time,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'adapters/python'))
from tactile_env import FR3TactileEnv,G1TactileEnv,CONTRACT
RECORD=[]
class ContractSmoke(unittest.TestCase):
 def run_case(self,name,factory):
  explicit={k:v for k,v in os.environ.items() if k.startswith("TACTILE_")}
  env=factory()
  try:
   obs,info=env.reset();self.assertEqual(info['contract'],CONTRACT)
   self.assertTrue(np.isfinite(obs['pressure_kPa']).all())
   for key,value in env.opts.get('backend_environment',{}).items():self.assertEqual(os.environ.get(key),explicit.get(key,str(value)))
   rows=[]
   for _ in range(5):
    obs,reward,terminated,truncated,info=env.step(None);rows.append(info)
    self.assertFalse(terminated,str(info));self.assertFalse(truncated);self.assertEqual(info['native_N'],0);self.assertGreater(info['min_J'],0);self.assertGreater(info['min_d_mm'],0);self.assertEqual(info['overflow'],0)
    self.assertEqual(obs['Hall_uT'].shape,(2,9 if name.startswith('FR3') else 112,3));self.assertGreater(np.linalg.norm(obs['Hall_uT']),1e-9)
    for key in ['joint_qpos','joint_qvel','wrench_N_Nm','pressure_kPa','Hall_uT']:self.assertTrue(np.isfinite(obs[key]).all())
   old=obs['joint_qpos'].copy();obs['joint_qpos'][:]=123.;self.assertFalse(np.all(env.data.qpos[env.qids]==123.))
   env.reset();self.assertEqual(env.data.time,0.)
   RECORD.append(dict(name=name,passed=True,rows=rows,Hall_shape=list(obs['Hall_uT'].shape),pressure_shape=list(obs['pressure_kPa'].shape),scope='five interface steps, default controlled fixture/nominal hold; not grasp/walking gate'))
  finally:env.close();env.close()
 def test_fr3_analytic(self):
  old=os.environ.get('TACTILE_MG_FUSED');os.environ['TACTILE_MG_FUSED']='0'
  try:self.run_case('FR3_analytic',FR3TactileEnv)
  finally:
   if old is None:os.environ.pop('TACTILE_MG_FUSED',None)
   else:os.environ['TACTILE_MG_FUSED']=old
 def test_fr3_stl(self):
  old=os.environ.get('TACTILE_EXPERIMENTAL_MESH');os.environ.pop('TACTILE_EXPERIMENTAL_MESH',None)
  with self.assertRaisesRegex(ValueError,'TACTILE_EXPERIMENTAL_MESH=1'):FR3TactileEnv(mesh_file=R/'tests/assets/stl/box12.stl')
  os.environ['TACTILE_EXPERIMENTAL_MESH']='1'
  try:self.run_case('FR3_STL',lambda:FR3TactileEnv(mesh_file=R/'tests/assets/stl/box12.stl'))
  finally:
   if old is None:os.environ.pop('TACTILE_EXPERIMENTAL_MESH',None)
   else:os.environ['TACTILE_EXPERIMENTAL_MESH']=old
 def test_fr3_stl_exact(self):
  saved={k:os.environ.get(k) for k in ('TACTILE_EXPERIMENTAL_MESH','TACTILE_MESH_EXACT_IPC','TACTILE_MESH_EXACT_IPC_WEIGHT')}
  os.environ.update(TACTILE_EXPERIMENTAL_MESH='1',TACTILE_MESH_EXACT_IPC='1',TACTILE_MESH_EXACT_IPC_WEIGHT='.001')
  try:self.run_case('FR3_STL_exact',lambda:FR3TactileEnv(mesh_file=R/'tests/assets/stl/box12.stl'))
  finally:
   for k,v in saved.items():
    if v is None:os.environ.pop(k,None)
    else:os.environ[k]=v
 def test_g1(self):self.run_case('G1',lambda:G1TactileEnv(hall_stride=1))
if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractSmoke))
 out=R/'runs/T7_env';out.mkdir(exist_ok=True);(out/'metrics.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,rows=RECORD,contract=CONTRACT,module_sha256=hashlib.sha256((R/'adapters/python/tactile_env.py').read_bytes()).hexdigest(),test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 sys.exit(0 if result.wasSuccessful() else 1)

