"""Native articulated cable and two independent, interacting h1.4 pads."""
import signal
import argparse,ctypes as ct,hashlib,json,os,sys,time,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
root=Path(__file__).resolve().parents[2];A=root/'scenes/fr3'
sys.path.insert(0,str(root/'adapters/python'))
import fr3_mount
from unified import NativePair,mesh_path,cp
import mujoco as mj
pa=argparse.ArgumentParser();pa.add_argument('links',type=int,choices=(16,24));pa.add_argument('--checkpoint',type=int,default=0);pa.add_argument('--resume',type=Path);pa.add_argument('--steps',type=int,default=385);pa.add_argument('--tag',default='run');pa.add_argument('--force',type=float,default=.45);args=pa.parse_args()
n=args.links;dst=Path(os.environ['TACTILE_OUTPUT'])/f'{args.tag}_{n}_dual{os.getenv("DUAL_PAD","0")}.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
mesh=mesh_path('fr3','online');xml=A/f'cable_{n}.xml'
tree=ET.parse(xml).getroot();tree.find('compiler').set('meshdir',str(xml.parent/'assets'))
world=tree.find('worldbody');carrier=ET.SubElement(world,'body',name='carriage',mocap='true')
for s in ('left','right'):
    old=world.find(f"body[@name='fr3_{s}finger']");world.remove(old);carrier.append(old)
extension=ET.SubElement(tree,'extension');plugin=ET.SubElement(extension,'plugin',plugin='tactile.unified');sensor=ET.SubElement(tree,'sensor')
for s in ('left','right'):
    inst=ET.SubElement(plugin,'instance',name=s)
    for key,value in dict(face=s+'_face',profile='fr3',target='segment_0',nodes=str(len(np.load(mesh)['xyz_mm'])),segments=str(n)).items():ET.SubElement(inst,'config',key=key,value=value)
    ET.SubElement(sensor,'plugin',instance=s)
build=Path(os.environ.get('TACTILE_LIBRARY_DIR',root/'build'));core=build/'libtactile_sim.so';so=build/'libtactile_mujoco.so';ct.CDLL(str(core),mode=ct.RTLD_GLOBAL);mj.mj_loadPluginLibrary(str(so));lib=ct.CDLL(str(so));P=ct.c_void_p
lib.pilot_trace.argtypes=[P,ct.c_int,P];lib.chain_wrenches.argtypes=[P,ct.c_int,ct.c_int,P]
doc=ET.tostring(tree,encoding='unicode')
m=mj.MjModel.from_xml_string(doc);d=mj.MjData(m);jaw=[m.joint(f'fr3_finger_joint{k}').qposadr[0] for k in (1,2)]
sites=[m.site(s+'_face').id for s in ('left','right')]
cmd=fr3_mount.CABLE_START_M;d.qpos[jaw]=cmd;d.ctrl[:]=cmd;mj.mj_kinematics(m,d)
mid=d.site_xpos[sites].mean(0);pitch=.300/n
world.find("body[@name='link_0']").set('pos',' '.join(map(str,mid-np.array([1.25*pitch,0,0]))))
doc=ET.tostring(tree,encoding='unicode');scene=dst.with_suffix('.xml');scene.write_text(doc)
m=mj.MjModel.from_xml_string(doc);d=mj.MjData(m);d.qpos[jaw]=cmd;d.ctrl[:]=cmd;mj.mj_kinematics(m,d)
g=m.geom('segment_0').id;geoms=[m.geom(f'segment_{k}').id for k in range(n)];bodies=m.geom_bodyid[geoms];pitch_mm=1000*pitch
def pose(site):
    A0=d.site_xmat[site].reshape(3,3);B=d.geom_xmat[g].reshape(3,3);o=d.site_xpos[site]-.0074*A0[:,2];return np.r_[(B.T@A0).ravel(),1000*A0.T@(d.geom_xpos[g]-o)]
options=json.loads((root/'configs/default_runtime.json').read_text())['fr3']
options['max_N']=float(os.getenv('FR3_TOL',str(options['max_N'])))
options['seed']=int(os.getenv('FR3_SEED',str(options['seed'])))
subdivision=int(str(options['surface_subdiv_by_kind']['chain' if 'chain' in __file__ else 'box']))
options['cached_lu']=int(os.getenv('FR3_CACHE_LU',str(options['cached_lu'])))
binding_start=time.perf_counter()
pair=NativePair(lib,m,d,solver_options=options,family='fr3',mode='online',kind='chain',seeds=[(pose(i),None) for i in sites],subdiv=subdivision,compensate=True)
binding_wall_ms=(time.perf_counter()-binding_start)*1000

lib.set_chain_search_options.argtypes=[P,ct.c_int,ct.c_int]
for side in range(2):
    if lib.set_chain_search_options(d._address,side,int(os.getenv("CHAIN_CERT","0"))):raise RuntimeError("chain certificate setup")
rows=[];result=dict(inputs={str(f):sha(f) for f in (xml,scene,mesh,core,so,Path(__file__),root/'adapters/python/unified.py')},dt_s=m.opt.timestep,links=n,pitch_mm=pitch_mm,gravity=m.opt.gravity.tolist(),setpoint_N=args.force,requested=args.steps,complete=False,rows=rows)
def save():
    t=dst.with_suffix('.part');t.write_text(json.dumps(result,allow_nan=False));t.replace(dst)
profile=os.environ.get('TACTILE_PROFILE_STAGES')=='1'
lib.native_stage_times.argtypes=[P,ct.c_int,P]
first=0
max_time=int(os.getenv('BATCH_S','1650'));start=time.monotonic();N=0.;previous_mocap=0.
if args.resume:
    with np.load(args.resume) as ck:
        fr3_mount.check_snapshot(ck)
        first=int(ck['frame']);N=float(ck['normal']);cmd=float(ck['cmd']);previous_mocap=float(ck['travel'])
        if 'field_0' not in ck:raise ValueError('resident snapshot is missing FEM history')
        samples=[(ck[f'info_{i}'],ck[f'field_{i}'],ck[f'velocity_{i}'] if f'velocity_{i}' in ck else None) for i in range(2)]
        pair.set_state((ck['state'],samples))
    result['inputs'][str(args.resume)]=sha(args.resume)
result.update(subdiv=subdivision,first=first,dual=int(os.getenv('DUAL_PAD','0')),profile=profile,flags={key:os.getenv(key) for key in ('CHAIN_CERT','TACTILE_SAMPLE32','TACTILE_LAZY_FAN','TACTILE_LAG_SPD','TACTILE_SKIP_AIR_POINTS','TACTILE_FR3_LOCAL_SEED','TACTILE_PARALLEL_CHAIN_CCD')},options=options)
try:
    for k in range(first,args.steps):
        if time.monotonic()-start>max_time:raise TimeoutError('batch limit')
        phase='close' if k<28 else 'hold' if k<70 else 'slide' if k<350 else 'release'
        if phase=='close':cmd-=.000027
        elif phase in ('hold','slide'):cmd+=np.clip(.000028*(N-args.force),-.000016,.000016)
        else:cmd+=.000055
        cmd=float(np.clip(cmd,*fr3_mount.CABLE_LIMITS_M));d.ctrl[:]=cmd
        travel=np.clip(k-69,0,280)*.00020
        d.mocap_pos[0,0]=travel
        d.xfrc_applied[bodies[-1],:3]=[min((k+1)/25.,1.)*.60,0.,.032]
        audit=os.getenv('SURFACE_WITNESS') and k+1 in (20,70,150,300)
        if audit:
         from surface_witness import previous,score
         predecessor=previous(pair,m,d)
        dst.with_suffix('.attempt').write_text(str(k+1))
        signal.alarm(180)
        a,b=cp.cuda.Event(),cp.cuda.Event();a.record();a.synchronize();dq=d.qvel.copy();t=time.perf_counter();mj.mj_step(m,d);mj_ms=(time.perf_counter()-t)*1000;b.record();b.synchronize();wall=1000*(time.perf_counter()-t)
        signal.alarm(0)
        w=d.sensordata.reshape(2,33);diag=np.empty((2,12));link=np.empty((2,n,6))
        rot=d.site_xmat[sites].reshape(2,3,3);F=np.einsum('pij,pj->pi',rot,w[:,:3]);N=float(np.mean(abs(w[:,2])))
        for s in (0,1):
            lib.pilot_trace(d._address,s,diag[s].ctypes.data);assert lib.chain_wrenches(d._address,s,n,link[s].ctypes.data)==0
        assert np.isfinite(w).all() and (diag[:,10:12]>0).all() and (diag[:,9]<=options['max_N']).all()
        assert np.max(abs(link.sum(1)-w[:,:6]))<1e-7
        native=0.
        for i,c in enumerate(d.contact):
            if any(h in geoms for h in c.geom):
                z=np.zeros(6);mj.mj_contactForce(m,d,i,z);native+=np.linalg.norm(z[:3])
        center=d.site_xpos[sites].mean(0);seams=d.xanchor[[m.joint(f'joint_{j}').id for j in range(1,n)]]
        work=0.;h=m.opt.timestep
        for j in range(2):
            origin=d.site_xpos[sites[j]]-.0074*rot[j,:,2]
            jacv=np.zeros((3,m.nv));jacw=np.zeros_like(jacv)
            for body,wl in zip(bodies,link[j]):
                mj.mj_jac(m,d,jacv,jacw,origin,body)
                work-=h*((rot[j]@wl[:3])@(jacv@dq)+(rot[j]@wl[3:])@(jacw@dq))
            mj.mj_jac(m,d,jacv,jacw,origin,m.site_bodyid[sites[j]])
            work+=h*((rot[j]@w[j,:3])@(jacv@dq)+(rot[j]@w[j,3:6])@(jacw@dq))
        work+=F[:,0].sum()*(travel-previous_mocap)
        stats=np.zeros((2,19))
        if profile:
            for j in (0,1):assert lib.native_stage_times(d._address,j,stats[j].ctypes.data)==0
        rows.append(dict(step=k+1,mj_step_wall_ms=mj_ms,total_contact_work_J=float(work),stages_per_pad=stats.tolist() if profile else None,phase=phase,wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(a,b),carriage_x_mm=1000*travel,
          normal_N=N,pad_Fx_N=F[:,0].tolist(),carriage_tangential_work_J=float(F[:,0].sum()*(travel-previous_mocap)),individual_pad_load_N=np.abs(w[:,2]).tolist(),
          body_force_norm_N=np.linalg.norm(link[:,:,:3],axis=2).tolist(),wrench_closure_N_Nm=float(np.max(abs(link.sum(1)-w[:,:6]))),seam_offsets_mm=(1000*(center[0]-seams[:,0])).tolist(),
          Hall_18_uT=(1e6*w[:,6:]).reshape(18,3).tolist(),native_N=native,min_J=float(diag[:,10].min()),min_d_mm=float(diag[:,11].min()),max_N=float(diag[:,9].max()),newton=diag[:,6].tolist()))
        exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
        for side in (0,1):lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
        rows[-1]['primary_exit_info']=exits.tolist()
        if audit:rows[-1]['independent_cpu']=score(pair,predecessor,w,'chain')
        if os.getenv('TRACE_WORK')=='1':
         rows[-1]['binding_wall_ms']=binding_wall_ms
         if os.getenv('TACTILE_PAIRED_GCR'):
          lib.paired_linear_calls.argtypes=[P];rows[-1]['pair_linear_calls']=lib.paired_linear_calls(d._address)
         for method,size,dtype in [('initial_seed_diagnostic',4,'d'),('native_lu_stats',4,'i'),('native_search_counts',4,'i'),('graph_phase_times',8,'d'),('lagged_cholesky_counts',2,'i')]:
          stats=np.zeros((2,size),dtype);fn=getattr(lib,method);fn.argtypes=[P,ct.c_int,P]
          for j in (0,1):fn(d._address,j,stats[j].ctypes.data)
          rows[-1][method]=stats.tolist()
        if k+1==args.checkpoint:
            state,samples=pair.get_state()
            extra={}
            for i,(info,field,velocity) in enumerate(samples):
                extra[f'info_{i}']=info;extra[f'field_{i}']=field
                if velocity is not None:extra[f'velocity_{i}']=velocity
            np.savez_compressed(dst.with_suffix('.npz'),fr3_mount=fr3_mount.MODEL,state=state,frame=k+1,cmd=cmd,normal=N,travel=travel,**extra)
        previous_mocap=travel
        save()
    result['complete']=True
except BaseException as exc:
    result['error']=repr(exc)
    class Row(ct.Structure):
        _fields_=[(name,ct.c_double) for name in 'max_N l2_N min_J gap_mm defect du alpha'.split()]+[('backtracks',ct.c_int)]
    class Log(ct.Structure):
        _fields_=[(name,ct.c_int) for name in 'status nit factors syncs'.split()]+[('iterations',Row*96)]
    result['failed_traces']=[]
    for side in (0,1):
        counters=(ct.c_int*8)();log=Log();lib.failure_trace.argtypes=[P,ct.c_int,ct.POINTER(Log),ct.POINTER(ct.c_int)]
        lib.failure_trace(d._address,side,ct.byref(log),counters)
        result['failed_traces'].append(dict(status=log.status,trace=[{name:(getattr(v,name) if np.isfinite(getattr(v,name)) else None) for name,_ in Row._fields_} for v in log.iterations[:log.nit]]))
finally:
    save();pair.close()
print(dst,len(rows),result.get('error','complete'),flush=True)
if not result['complete']:raise SystemExit(2)
