"""Independent CPU FP64 full-pad audit against analytic geometry of an STL box.
The production mesh BVH/pair code is NOT called by this reference."""
import argparse,itertools,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'apps/verification')]
import mujoco as mj
from fr3_cpu import assemble
def main(args):
 folder=Path(args.input);record=json.loads((folder/'mesh_static.json').read_text())
 if not record['complete']:raise ValueError('cannot certify incomplete run')
 # Load the saved expanded scene to recover MuJoCo's compiled target frame.
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'))
 model=mj.MjModel.from_xml_path(str(folder/'mesh_static.xml'))
 geom=model.geom('object_native').id;asset=model.geom_dataid[geom]
 lo=model.mesh_vertadr[asset];nv=model.mesh_vertnum[asset];vertices=1000*np.array(model.mesh_vert[lo:lo+nv],dtype=float)
 center=.5*(vertices.min(0)+vertices.max(0));half=.5*np.ptp(vertices,axis=0)
 # This independent reference is explicitly restricted to a rectangular box.
 slab_axis=int(np.argmin(half))
 if not (np.sort(half)[1]>4*np.sort(half)[0]):
  raise ValueError('reference is restricted to the known thin square-box fixture')
 planar_radius=float(np.min(np.delete(half,slab_axis))/np.sqrt(2))
 # The generated fixture has a square planar footprint. Even if MuJoCo rotates
 # its equal-inertia in-plane axes, this disk is strictly inside that footprint.
 # Every audited sample is checked below; this is NOT a generic STL oracle.
 z=np.load(ROOT/'profiles/fr3/h1.4_z4f1.npz');X=z['xyz_mm'];T=z['tet'];fixed=z['fixed'];mat=z['mat']
 faces=np.concatenate([T[:,list(i)] for i in itertools.combinations(range(4),3)])
 faces=np.unique(np.sort(faces[(X[faces,2]==7.4).all(1)],axis=1),axis=0)
 cal=json.loads((ROOT/'configs/calibrated_shared_material.json').read_text())
 scale=json.loads((ROOT/'profiles/fr3/equivalent_modulus.json').read_text())['coefficient']
 rows=[]
 for path in sorted(folder.glob('mesh_static_f*.npz')):
  frame=int(path.stem.rsplit('_f',1)[1]);state=np.load(path)
  for side in (0,1):
   u=state['u'][side];old=state['previous'][side];pose=state['pose'][side];prev=state['prior'][side];anchor=state['anchor'][side]
   R=pose[:9].reshape(3,3);prior=prev[:9].reshape(3,3);moment=np.zeros(3);min_gap=[np.inf]
   def provider(pos,before,area,w,ix):
    x=(pos-pose[9:])@R.T;relative=x-center
    gaps=np.abs(relative)-half;delta=np.sign(relative)*np.maximum(gaps,0)
    length=np.linalg.norm(delta,axis=2);which=gaps.argmax(2)
    n=np.divide(delta,np.maximum(length,1e-30)[:,:,None]);d=np.where(length>0,length,gaps.max(2))
    used=np.zeros(w.shape[:2],bool);used[:,::8]=w[:,::8,3]>0
    tangential=np.delete(relative,slab_axis,axis=2)
    if not (np.linalg.norm(tangential[used],axis=1)<planar_radius-1.e-8).all():
     raise ValueError('sample outside independently guaranteed planar fixture footprint')
    if not (which[used]==slab_axis).all():
     raise ValueError('sample contacts nonplanar fixture feature')
    if not (d[used]>0).all():raise ValueError('nonpositive CPU sample gap')
    min_gap[0]=min(min_gap[0],float(d[used].min()))
    d=np.where(used,d,.005);normal=n@R
    xp=(before-prev[9:])@prior.T
    slip=(x-xp+np.einsum('fqa,faj->fqj',w[:,:,:3],anchor[ix]))@R
    slip-=normal*np.sum(normal*slip,2)[:,:,None]
    ell=np.linalg.norm(slip,axis=2)
    phi=np.where(ell<.05,2/.05-ell/.05**2,1/np.maximum(ell,.05))
    t=np.minimum(d/.005,1.)
    pressure=area[:,None]*w[:,:,3]*5*(2*(t-1)*np.log(t)+(t-1)**2/t)
    traction=pressure[:,:,None]*(normal-.3*phi[:,:,None]*slip)
    moment[:]+=np.cross(pos,traction).sum((0,1))*.001
    return traction
   maxr,l2,J,F=assemble(X,T,fixed,mat,faces,state['rule'][side],u,old,pose,prev,anchor,scale,cal,
                       dt_s=float(state['step_dt_s']),traction_provider=provider)
   force_diff=float(np.linalg.norm(F-state['wrench'][side,:3]))
   moment_diff=float(np.linalg.norm(moment-state['wrench'][side,3:6]))
   row=dict(frame=frame,side=side,reference_force_N=F.tolist(),reference_moment_Nm=moment.tolist(),max_N=float(maxr),L2_N=float(l2),min_J=float(J),
            min_sample_d_mm=min_gap[0],force_diff_N=force_diff,moment_diff_Nm=moment_diff)
   reference_tangent=F[:2];published_tangent=state['wrench'][side,:2]
   row['tangent_error_N']=float(np.linalg.norm(reference_tangent-published_tangent))
   row['tangent_error_pct']=100*row['tangent_error_N']/max(float(np.linalg.norm(reference_tangent)),1.e-9)
   row['pass']=bool(maxr<=.001 and force_diff<1e-9 and J>0 and min_gap[0]>0)
   rows.append(row)
 report=dict(scope='independent CPU material reassembly plus analytic Plane/slab reference on a verified interior footprint of the square-box test fixture; CCD separate',
             rows=rows,pass_all=all(r['pass'] for r in rows),checked=len(rows))
 report['provenance']={'source_sha256':{
   str(file.relative_to(ROOT)):hashlib.sha256(file.read_bytes()).hexdigest()
   for file in [Path(__file__),ROOT/'apps/verification/fr3_cpu.py',ROOT/'apps/verification/mesh_numpy_reference.py']},
   'input_sha256':{str(file):hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in [ROOT/'configs/calibrated_shared_material.json',
                                ROOT/'profiles/fr3/equivalent_modulus.json',
                                ROOT/'profiles/fr3/h1.4_z4f1.npz']},
   'state_sha256':{file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                   for file in folder.glob('*.npz')}}
 (folder/'independent_cpu.json').write_text(json.dumps(report,indent=2))
 print(json.dumps(report,indent=2))
 return 0 if report['pass_all'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);sys.exit(main(p.parse_args()))

