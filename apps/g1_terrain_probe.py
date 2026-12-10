"""Controlled G1 foot fixture: rigid ankle/body, translation only; not ONNX walking."""
import hashlib
import argparse,ctypes as ct,json,os,sys,time,subprocess,signal
from pathlib import Path
import numpy as np
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'adapters/python')]
import mujoco as mj
from unified import NativePair,cp
def main(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 cfg=json.loads((ROOT/'configs/default_runtime.json').read_text())['g1']
 for k in cfg.get('disabled_backend',[]):os.environ.pop(k,None)
 os.environ.update(cfg['backend_environment'])
 phi=np.deg2rad(a.angle);c,s=np.cos(phi),np.sin(phi);B=np.array([[1,0,0],[0,c,-s],[0,s,c]])
 path=ROOT/'profiles/g1/compact_Z4B.npz'
 X=np.load(path)['nodes'];nf=len(X)
 kind='box' if a.case in ('step','box_flat') else 'plane'
 if kind=='box':cfg=dict(cfg,compact_features=a.compact_features if a.compact_features is not None else 1)
 if kind=='box':os.environ['TACTILE_EXPERIMENTAL_G1_BOX']='1';os.environ['TACTILE_MG_REUSE']=str(a.mg_reuse) # Explicit A/B; final residual certificate unchanged.
 h=a.height_mm*.001 if a.case=='step' else 0.
 root=ET.Element('mujoco',model='G1 controlled translation fixture')
 ET.SubElement(root,'option',timestep='.001',gravity='0 0 0',integrator='Euler')
 wb=ET.SubElement(root,'worldbody')
 geo=dict(name='terrain',type=kind,contype='0',conaffinity='0',quat=f'{np.cos(phi/2)} {np.sin(phi/2)} 0 0')
 if kind=='box':geo.update(size=f'.5 .5 {h/2 if a.case=='step' else .05}',pos=f'0 {.455 if a.case=="step" else 0} {h/2 if a.case=="step" else -.05}')
 else:geo.update(size='1 1 .1')
 ET.SubElement(wb,'geom',**geo)
 ext=ET.SubElement(ET.SubElement(root,'extension'),'plugin',plugin='tactile.unified');sen=ET.SubElement(root,'sensor')
 for j,side in enumerate(('left','right')):
  origin=B@np.array([-.049+(j*.30),-.115,h+.00740525])
  body=ET.SubElement(wb,'body',name=side+'_foot',pos=' '.join(map(str,origin)),quat=f'{np.cos(phi/2)} {np.sin(phi/2)} 0 0')
  ET.SubElement(body,'inertial',pos='0 0 0',mass='17.5',diaginertia='.1 .1 .1')
  for ax,axis in ([('n','0 0 1')] if a.case=='step' else [('t','0 1 0'),('n','0 0 1')]):ET.SubElement(body,'joint',name=side+'_'+ax,type='slide',axis=axis,damping='1')
  ET.SubElement(body,'geom',name=side+'_visual',type='box',size='.037 .104 .002',pos='.049 .115 .002',rgba='.3 .3 .4 1',contype='0',conaffinity='0',mass='0')
  ET.SubElement(body,'site',name=side+'_insole_pcb',quat='0 1 0 0',size='.001')
  inst=ET.SubElement(ext,'instance',name=side)
  for k,v in dict(face=side+'_insole_pcb',target='terrain',nodes=str(nf),profile='g1').items():ET.SubElement(inst,'config',key=k,value=v)
  ET.SubElement(sen,'plugin',name=side+'_force_hall',instance=side)
 xml=ET.tostring(root,encoding='unicode');(out/'scene.xml').write_text(xml)
 mj.mj_loadPluginLibrary(str(ROOT/'build/libtactile_mujoco.so'));lib=ct.CDLL(str(ROOT/'build/libtactile_mujoco.so'));P=ct.c_void_p
 m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m);mj.mj_kinematics(m,d)
 sites=[m.site(side+'_insole_pcb').id for side in ('left','right')];terrain=m.geom('terrain').id
 def pose(i):
  A=d.site_xmat[i].reshape(3,3);G=d.geom_xmat[terrain].reshape(3,3)
  return np.r_[(G.T@A).ravel(),1000*A.T@(d.geom_xpos[terrain]-d.site_xpos[i])]
 rows=[];meta=dict(case=a.case,angle_deg=a.angle,height_mm=a.height_mm,kind=kind,rounding_mm=.5 if kind=='box' else None,grid=str(path),git_commit=(subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip() if (ROOT/'.git').exists() else (ROOT/'SOURCE_COMMIT').read_text().strip()),dt_s=.001,mu=.3,mu_source='Layout constructor frozen production coefficient',complete=False,fixture='controlled G1 foot geometry; all ankle rotations/body locked; two tangent/normal translations per foot, 17.5kg lumped supported mass; NOT ONNX locomotion',rows=rows,solver_options=cfg,backend_environment={k:v for k,v in os.environ.items() if k.startswith('TACTILE_')})
 meta['sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'adapters/python/unified.py',ROOT/'adapters/mujoco/unified.cu',path,ROOT/'configs/calibrated_shared_material.json',ROOT/'configs/default_runtime.json',ROOT/'build/libtactile_sim.so',ROOT/'build/libtactile_mujoco.so']}
 if kind=='box':
  meta['step_overhang_scope']='toe/front local y > -70mm; heel local y about -201mm remains on platform'
  meta['actual_box_half_mm']=(1000*np.asarray(m.geom('terrain').size)).tolist()
  meta['actual_box_top_world_mm']=float(1000*(d.geom_xpos[terrain,2]+m.geom('terrain').size[2]))
  if a.case=='step' and abs(2*meta['actual_box_half_mm'][2]-a.height_mm)>1e-9:raise ValueError('compiled step height mismatch')
 pair=None
 try:
  pair=NativePair(lib,m,d,solver_options=cfg,family='g1',mode='Z4B',kind=kind,object_geom_name='terrain',seeds=[(pose(i),None) for i in sites],linear_solver='g1_mg4',subdiv=1,box_search=(2,1,1) if kind=='box' else None)
  meta['mg_backend_actual']=[{k:p.graph_info.get(k) for k in ('reuse_requested','reuse_enabled')} for p in pair.pads]
  lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.configure_g1_delivery.argtypes=[P,ct.c_int,ct.c_int,ct.c_int]
  for j in (0,1):lib.configure_g1_delivery(d._address,j,20,0)
  baseline_hall=np.zeros((2,112,3));lib.prescribed_g1_field.argtypes=[P,ct.c_int,P,ct.c_int]
  for j in (0,1):
   if lib.prescribed_g1_field(d._address,j,baseline_hall[j].ctypes.data,112):raise RuntimeError('unloaded Hall reference failed')
  if a.frozen_contact_probe:
   lib.inspect_frozen_contact.argtypes=[P,ct.c_int,P];checks=[]
   for side,pad in enumerate(pair.pads):
    with pad.stream:
     u=np.zeros_like(pad.X);u[:,2]=(.00525-.0049)*pad.X[:,2]/7.4;u[pad.fixed]=0
     pad.q.set(u);pad.previous.set(u);pad.prior.set(pad.pose.get());buf=cp.empty((len(pad.faces),pad.rule.shape[1],3),'d')
     if lib.inspect_frozen_contact(d._address,side,buf.data.ptr):raise RuntimeError('frozen contact inspection')
     pad.stream.synchronize();f=buf.get().sum((0,1));rule=pad.rule.get()
    area=np.linalg.norm(np.cross(pad.X[pad.faces[:,1]]-pad.X[pad.faces[:,0]],pad.X[pad.faces[:,2]]-pad.X[pad.faces[:,0]]),axis=1)/2
    count=9 if kind=='box' else 3;ratio=float(np.sum(area[:,None]*rule[:,:count,3])/area.sum())
    checks.append(dict(force_pad_N=f.tolist(),surface_area_ratio=ratio,all_feature_slots_ratio=float(np.sum(area[:,None]*rule[:,:,3])/area.sum()),expected_total_contact_N=float(area.sum()*5*(2*(-.02)*np.log(.98)+.02**2/.98)),order=rule.shape[1]))
   meta.update(complete=True,scope='frozen uniform-gap contact quadrature diagnostic ONLY, not equilibrium or dynamic terrain acceptance',frozen_gap_mm=.0049,frozen_contact_checks=checks)
   (out/'metrics.json').write_text(json.dumps(meta,indent=2));pair.close();pair=None;print(json.dumps(meta),flush=True);return 0
  for k in range(a.steps):
   # Quasistatic prescribed preload followed by true translational mj_step.
   # Load ramps over 0.2s; no policy/controller consumes truth slip.
   ramp=min(1.,k/200.)
   force=B@np.array([0.,-17.5*9.81*np.sin(phi)*ramp,-17.5*9.81*np.cos(phi)*ramp])
   for side in ('left','right'):d.xfrc_applied[m.body(side+'_foot').id,:3]=force
   if k==a.steps-1:old_state=[p.q.get() for p in pair.pads];old_pose=[p.pose.get() for p in pair.pads]
   b,e=cp.cuda.Event(),cp.cuda.Event();b.record();tick=time.perf_counter()
   signal.alarm(60);mj.mj_step(m,d);signal.alarm(0);e.record();e.synchronize()
   metric=np.zeros((2,12));wrenches=[];hall=[]
   for j,site in enumerate(sites):
    lib.pilot_trace(d._address,j,metric[j].ctypes.data)
    adr=int(m.sensor(('left','right')[j]+'_force_hall').adr[0]);raw=d.sensordata[adr:adr+342];R=d.site_xmat[site].reshape(3,3)
    wrenches.append(np.r_[R@raw[:3],R@raw[3:6]].tolist());hall.extend(raw[6:].reshape(112,3).tolist())
   native=0.
   for ci in range(d.ncon):
    cf=np.zeros(6);mj.mj_contactForce(m,d,ci,cf);native+=float(np.linalg.norm(cf[:3]))
   row=dict(i=k,qpos=d.qpos.tolist(),wall_ms=1000*(time.perf_counter()-tick),event_ms=cp.cuda.get_elapsed_time(b,e),check=metric[:,9:12].tolist(),wrenches=wrenches,native_N=native,contacts=int(d.ncon),Hall_finite=bool(np.isfinite(hall).all()))
   rows.append(row)
   if k==0:
    p=pair.pads[0];rule=p.rule.get();area=np.linalg.norm(np.cross(p.X[p.faces[:,1]]-p.X[p.faces[:,0]],p.X[p.faces[:,2]]-p.X[p.faces[:,0]]),axis=1)/2
    total=float(area.sum());regular=9 if kind=='box' else 3
    meta['weight_check']=dict(total_area_mm2=total,all_slots_ratio=float((area[:,None]*rule[:,:,3]).sum()/total),surface_quadrature_ratio=float((area[:,None]*rule[:,:regular,3]).sum()/total),order=int(rule.shape[1]),base_points=3)
    if kind=='box' and abs(meta['weight_check']['surface_quadrature_ratio']-1)>1e-6:raise RuntimeError('physical surface quadrature normalization gate failed')
   if not (metric[:,10:12]>0).all() or not (metric[:,9]<=cfg['max_N']).all() or not row['Hall_finite']:raise RuntimeError('physical gate')
   if k%20==0:(out/'metrics.json').write_text(json.dumps(meta))
  meta['complete']=True
  q=np.array([r['qpos'] for r in rows]);start=max(0,len(q)//2)
  meta['steady_tangent_delta_mm']=[0.,0.] if a.case=='step' else (1000*(q[-1,[0,2]]-q[start,[0,2]])).tolist()
  meta['tangential_dofs_locked']=a.case=='step'
  meta['sliding']=bool(np.max(np.abs(meta['steady_tangent_delta_mm']))>.5)
  meta['timing']={key:dict(zip(('p50','p99','avg'),map(float,[np.percentile([r[key] for r in rows],50),np.percentile([r[key] for r in rows],99),np.mean([r[key] for r in rows]) ]))) for key in ('wall_ms','event_ms')}
  final_u=[p.q.get() for p in pair.pads];final_hall=np.zeros((2,112,3))
  for j in (0,1):
   if lib.prescribed_g1_field(d._address,j,final_hall[j].ctypes.data,112):raise RuntimeError('final field snapshot')
  meta['snapshot_Hall_scope']='untimed final-state readout; online held Hall retained separately'
  np.savez_compressed(out/'final.npz',u=final_u,rule=[p.rule.get() for p in pair.pads],Hall_T=final_hall.reshape(224,3),online_held_Hall_T=hall,Hall0_T=baseline_hall.reshape(224,3),face_force_N=[p.surface_force_buffer.get() for p in pair.pads],face_gap_mm=[p.surface_gap_buffer.get() for p in pair.pads],previous=old_state,prior=old_pose,pose=[p.pose.get() for p in pair.pads],wrench=wrenches)
 except Exception as exc:
  meta.update(error=repr(exc))
  if pair:
   class Row(ct.Structure):_fields_=[(n,ct.c_double) for n in 'max_N l2_N min_J gap_mm defect du alpha'.split()]+[('backtracks',ct.c_int)]
   class Log(ct.Structure):_fields_=[(n,ct.c_int) for n in 'status nit factors syncs'.split()]+[('iterations',Row*96)]
   meta['failure_trace']=[];lib.failure_trace.argtypes=[P,ct.c_int,ct.POINTER(Log),P]
   for j in (0,1):
    log=Log();counts=np.zeros(8,'i');lib.failure_trace(d._address,j,ct.byref(log),counts.ctypes.data)
    meta['failure_trace'].append(dict(status=log.status,rows=[{n:float(getattr(r,n)) if np.isfinite(getattr(r,n)) else None for n,_ in Row._fields_} for r in log.iterations[:log.nit]]))
  if pair:
   try:np.savez_compressed(out/'failure.npz',u=[p.q.get() for p in pair.pads],gaps=[p.surface_gap_buffer.get() for p in pair.pads],rule=[p.rule.get() for p in pair.pads],pose=[p.pose.get() for p in pair.pads],qpos=d.qpos,qvel=d.qvel)
   except Exception as capture_error:meta['capture_error']=repr(capture_error)
 finally:
  signal.alarm(0);(out/'metrics.json').write_text(json.dumps(meta,indent=2))
  if pair:pair.close()
 print(json.dumps({k:v for k,v in meta.items() if k!='rows'}),flush=True)
 return 0 if meta['complete'] else 2
if __name__=='__main__':
 def timeout(*_):raise TimeoutError('step timeout')
 signal.signal(signal.SIGALRM,timeout)
 p=argparse.ArgumentParser();p.add_argument('--compact-features',type=int,choices=[0,1]);p.add_argument('--mg-reuse',type=int,choices=[0,1],default=0);p.add_argument('--case',choices=['slope','step','box_flat'],default='slope');p.add_argument('--angle',type=float,default=0);p.add_argument('--height-mm',type=float,default=2);p.add_argument('--steps',type=int,default=1000);p.add_argument('--precheck',action='store_true');p.add_argument('--frozen-contact-probe',action='store_true');p.add_argument('--output',required=True);sys.exit(main(p.parse_args()))

