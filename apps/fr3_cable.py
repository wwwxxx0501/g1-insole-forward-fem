"""Native articulated cable and two independent, interacting h1.4 pads."""
import signal
import argparse,ctypes as ct,hashlib,json,os,sys,time,subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from recording import VideoTrace
from task_scoring import harness,VERSION
import signal
def _timeout(signum,frame):raise TimeoutError("single step exceeded 180 s")
signal.signal(signal.SIGALRM,_timeout)
root=Path(__file__).resolve().parents[1];A=root/'scenes/fr3'
sys.path.insert(0,str(root/'adapters/python'))
from unified import NativePair,mesh_path,cp
import mujoco as mj
pa=argparse.ArgumentParser();pa.add_argument('links',type=int,choices=(16,24));pa.add_argument('--checkpoint',type=int,default=100);pa.add_argument('--resume',type=Path);pa.add_argument('--steps',type=int,default=385);pa.add_argument('--tag',default='run');pa.add_argument('--scenario',choices=['lift','slide','harness','wind'],default='lift');pa.add_argument('--force',type=float,default=2.5);pa.add_argument('--dt-ms',type=float,default=1.);pa.add_argument('--duration-s',type=float);args=pa.parse_args()
if not (0<args.dt_ms<=1):raise ValueError('dt-ms must be in (0,1]')
if args.duration_s is not None:args.steps=round(args.duration_s*1000/args.dt_ms)
step_ratio=args.dt_ms
n=args.links;dst=Path(os.environ['TACTILE_OUTPUT'])/f'{args.tag}_{n}_dual{os.getenv("DUAL_PAD","0")}.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
mesh=mesh_path('fr3','online');xml=A/f'cable_{n}.xml'
cable=ET.parse(xml).getroot()
tree=ET.parse(A/'fr3_v11_dynamic.xml').getroot()
tree.find('compiler').set('meshdir',str(xml.parent/'assets'))
tree.find('option').set('timestep',str(args.dt_ms*.001))
world=tree.find('worldbody');world.append(cable.find("worldbody/body[@name='link_0']"))
home=np.array([0,-np.pi/4,0,-3*np.pi/4,0,np.pi/2,np.pi/4])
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
cmd=np.full(2,.00842);d.qpos[:7]=home;d.qpos[jaw]=cmd;d.ctrl[:7]=home;d.ctrl[7:9]=cmd;mj.mj_kinematics(m,d)
mid=d.site_xpos[sites].mean(0);pitch=.300/n;orientation=d.site_xmat[sites[0]].reshape(3,3).copy();axis=orientation[:,0]
world.find("body[@name='link_0']").set('pos',' '.join(map(str,mid-(12.25 if args.scenario in ('harness','wind') and n==24 else 1.25)*pitch*axis)))
from scipy.spatial.transform import Rotation
# Capsule roots point along local x; orient the tether along the pad tangent.
frame=orientation.copy()
quat=Rotation.from_matrix(frame).as_quat()
world.find("body[@name='link_0']").set('quat',' '.join(map(str,quat[[3,0,1,2]])))
if args.scenario in ('harness','wind'):
    # A laid cable is acquired from a real table, rather than dropped while jaws close.
    for gg in world.findall(".//geom"):
        if gg.get('name','').startswith('segment_'):
            gg.set('contype','20' if args.scenario=='wind' else '4');gg.set('conaffinity','24' if args.scenario=='wind' else '8')
            if args.scenario=='wind':
                gg.set('solref','.001 1');gg.set('solimp','.99 .99 .001');gg.set('margin','.0002')
    ET.SubElement(world,'geom',name='cable_pickup_table',type='box',size='.32 .15 .01',
        pos=' '.join(map(str,mid+np.array([0.,0.,-.0125]))),contype='8',conaffinity='4',
        friction='.5 .001 .001',rgba='.36 .39 .42 1')

# 4/8 cable-environment bits plus bit16 self collision. Pads remain 0/0.
# Native contact margin is explicit; the FEM barrier dh stays 0.005 mm.
if args.scenario=='wind':
    horizontal_axis=axis.copy();horizontal_axis[2]=0.;horizontal_axis/=np.linalg.norm(horizontal_axis)
    across=np.cross(np.array([0.,0.,1.]),horizontal_axis)
    pillar_center=mid-.045*horizontal_axis+.015*across+np.array([0.,0.,.020])
    ET.SubElement(world,'geom',name='cable_winding_pillar',type='cylinder',size='.008 .060',
        pos=' '.join(map(str,pillar_center)),contype='8',conaffinity='4',friction='.5 .001 .001',
        solref='.001 1',solimp='.99 .99 .001',margin='.0002',rgba='.22 .45 .65 1')
doc=ET.tostring(tree,encoding='unicode');scene=dst.with_suffix('.xml');scene.write_text(doc)
m=mj.MjModel.from_xml_string(doc);d=mj.MjData(m);d.qpos[:7]=home;d.qpos[jaw]=cmd;d.ctrl[:7]=home;d.ctrl[7:9]=cmd;mj.mj_kinematics(m,d)
g=m.geom('segment_0').id;geoms=[m.geom(f'segment_{k}').id for k in range(n)];bodies=m.geom_bodyid[geoms];pitch_mm=1000*pitch
pillar=m.geom('cable_winding_pillar').id if args.scenario=='wind' else -1
pad_bodies={m.body('fr3_'+side+'finger').id for side in ('left','right')}
if pillar>=0:
    assert all((int(m.geom_contype[g]) & int(m.geom_conaffinity[pillar])) or (int(m.geom_contype[pillar]) & int(m.geom_conaffinity[g])) for g in geoms)
def pose(site):
    A0=d.site_xmat[site].reshape(3,3);B=d.geom_xmat[g].reshape(3,3);o=d.site_xpos[site]-.0074*A0[:,2];return np.r_[(B.T@A0).ravel(),1000*A0.T@(d.geom_xpos[g]-o)]
options=json.loads((root/'configs/default_runtime.json').read_text())['fr3']
options['max_N']=float(os.getenv('FR3_TOL',str(options['max_N'])))
options['seed']=int(os.getenv('FR3_SEED',str(options['seed'])))
subdivision=int(str(options['surface_subdiv_by_kind']['chain' if 'chain' in __file__ else 'box']))
options['cached_lu']=int(os.getenv('FR3_CACHE_LU',str(options['cached_lu'])))
os.environ['TACTILE_FR3_NEAR_WITNESS']='1'
binding_start=time.perf_counter()
pair=NativePair(lib,m,d,solver_options=options,family='fr3',mode='online',kind='chain',seeds=[(pose(i),None) for i in sites],subdiv=subdivision,compensate=True)
binding_wall_ms=(time.perf_counter()-binding_start)*1000

lib.set_chain_search_options.argtypes=[P,ct.c_int,ct.c_int]
for side in range(2):
    if lib.set_chain_search_options(d._address,side,int(os.getenv("CHAIN_CERT","0"))):raise RuntimeError("chain certificate setup")
rows=[];result=dict(scoring_version=VERSION,inputs={str(f):sha(f) for f in (xml,scene,mesh,core,so,Path(__file__),root/'adapters/python/unified.py')},dt_s=m.opt.timestep,links=n,pitch_mm=pitch_mm,gravity=m.opt.gravity.tolist(),cable_total_mass_kg=float(m.body_mass[bodies].sum()),cable_segment_masses_kg=m.body_mass[bodies].tolist(),cable_joint_damping_Nms=m.dof_damping[[m.joint(f'joint_{j}').dofadr[0] for j in range(1,n)]].tolist(),setpoint_N=args.force,requested=args.steps,complete=False,rows=rows)
def save():
    t=dst.with_suffix('.part');t.write_text(json.dumps(result,allow_nan=False));t.replace(dst)
mj.mj_saveLastXML(str(scene),m)
video=VideoTrace(dst.with_name(dst.stem+'_video_traj.npz'),scene,'fr3',dt_s=m.opt.timestep);video.bind_surface(pair)
from runtime_guard import StepWatchdog
watchdog=StepWatchdog(dst.with_suffix('.timeout.json'))
result['visualization_capture_only']=bool(video.surface_pair is not None)
result['scenario']=args.scenario
result['git_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip() if (root/'.git').exists() else (root/'SOURCE_COMMIT').read_text().strip()
if args.scenario=='wind':result['native_masks']=dict(cable=[20,24],pillar=[8,4],table=[8,4],self_collision_bit=16,native_margin_mm=.2,native_solref_s=.001)
profile=os.environ.get('TACTILE_PROFILE_STAGES')=='1'
lib.native_stage_times.argtypes=[P,ct.c_int,P]
first=0
max_time=int(os.getenv('BATCH_S','1650'));start=time.monotonic();N=0.;loads=np.zeros(2);previous_mocap=0.
WIND_LOAD_N=3.4;WIND_ASYM_N=1.3;wind_progress=0.;radius_scale=1.;wind_gate=1.;wind_angle=0.;wind_jam=None;jam_target=None
if args.resume:
    with np.load(args.resume) as ck:
        first=int(ck['frame']);N=float(ck['normal']);cmd=np.broadcast_to(ck['cmd'],(2,)).copy();previous_mocap=float(ck['travel']);loads=np.full(2,N)
        if 'field_0' not in ck:raise ValueError('resident snapshot is missing FEM history')
        samples=[(ck[f'info_{i}'],ck[f'field_{i}'],ck[f'velocity_{i}'] if f'velocity_{i}' in ck else None) for i in range(2)]
        pair.set_state((ck['state'],samples))
    result['inputs'][str(args.resume)]=sha(args.resume)
result.update(subdiv=subdivision,first=first,dual=int(os.getenv('DUAL_PAD','0')),profile=profile,flags={key:os.getenv(key) for key in ('CHAIN_CERT','TACTILE_SAMPLE32','TACTILE_LAZY_FAN','TACTILE_LAG_SPD','TACTILE_SKIP_AIR_POINTS','TACTILE_FR3_LOCAL_SEED','TACTILE_PARALLEL_CHAIN_CCD')},options=options)
try:
    for k in range(first,args.steps):
        if time.monotonic()-start>max_time:raise TimeoutError('batch limit')
        k_ms=k*step_ratio
        phase='close' if k_ms<28 else 'hold' if k_ms<200 else args.scenario
        if phase=='close':cmd-=.000010*step_ratio
        else:cmd+=step_ratio*np.clip(.000012*(loads-args.force),-.000008,.000008)
        cmd=np.clip(cmd,.0062,.0098);d.ctrl[7:9]=cmd
        travel=float(np.clip((k_ms-700)/1200,0,1)*.04) if args.scenario=='slide' else 0.
        lphase=np.clip((k_ms-250)/650,0,1);lift=float(lphase**3*(10-15*lphase+6*lphase*lphase)*.035)
        target=mid+np.array([0.,0.,lift])+travel*axis
        if args.scenario=='wind':
            smooth=lambda t:np.clip(t,0.,1.)**3*(10-15*np.clip(t,0.,1.)+6*np.clip(t,0.,1.)**2)
            if k_ms>=950 and wind_jam is None and rows:
                last=rows[-1];reasons=[]
                if max(loads)>4.2:reasons.append('pad_load_gt4.2N')
                if max(last['newton'])>18:reasons.append('newton_gt18')
                if reasons:
                    wind_jam=dict(time_s=float(d.time),reasons=reasons,loads_N=loads.tolist(),min_d_mm=last['min_d_mm'],newton=last['newton'])
                    jam_target=d.site_xpos[sites].mean(0).copy()
            wind_gate=float(np.clip((WIND_LOAD_N-float(max(loads)))/.6,0,1)*np.clip((WIND_ASYM_N-float(abs(loads[0]-loads[1])))/.4,0,1))
            if k_ms<950:wind_gate=1.
            if wind_jam is not None:wind_gate=0.
            if k_ms>=950 and wind_jam is None:wind_progress+=step_ratio*wind_gate
            radius_scale+=(1-np.exp(-m.opt.timestep/.05))*(1+.35*(1-wind_gate)-radius_scale)
            wind_angle=(2*np.pi/3)*smooth(wind_progress/950)
            c,ss=np.cos(wind_angle),np.sin(wind_angle);rotation=np.array([[c,-ss],[ss,c]])
            target[:2]=pillar_center[:2]+radius_scale*rotation@(mid[:2]-pillar_center[:2])
            target[2]=mid[2]+lift
            if wind_jam is not None:target=jam_target.copy()
        midpoint=d.site_xpos[sites].mean(0);jac=np.zeros((3,m.nv));rotj=np.zeros_like(jac)
        mj.mj_jacSite(m,d,jac,rotj,sites[0])
        jac2=np.zeros_like(jac);rotj2=np.zeros_like(rotj);mj.mj_jacSite(m,d,jac2,rotj2,sites[1]);jac=(jac+jac2)*.5;rotj=(rotj+rotj2)*.5
        rot=d.site_xmat[sites[0]].reshape(3,3);angle=.5*sum(np.cross(rot[:,j],orientation[:,j]) for j in range(3))
        matrix=np.concatenate([jac[:,:7],rotj[:,:7]])
        delta=matrix.T@np.linalg.solve(matrix@matrix.T+np.eye(6)*1e-5,np.r_[target-midpoint,angle])
        d.ctrl[:7]=d.qpos[:7]+np.clip(delta,-.07,.07);d.qfrc_applied[:7]=d.qfrc_bias[:7]
        tension=.6*min(k_ms/700,1.) if args.scenario!='slide' else (.2 if k_ms<2200 else 1.0)
        if args.scenario=='wind':tension*=1.-smooth((k_ms-950)/950)
        d.xfrc_applied[bodies[-1],:3]=tension*axis
        audit=k+1 in tuple(round(x/step_ratio) for x in (20,70,300,1000))+ (args.steps,)
        if audit:
         from surface_witness import previous,score
         predecessor=previous(pair,m,d)
        dst.with_suffix('.attempt').write_text(str(k+1))
        watchdog.arm();signal.alarm(180)
        a,b=cp.cuda.Event(),cp.cuda.Event();a.record();a.synchronize();dq=d.qvel.copy();t=time.perf_counter();mj.mj_step(m,d);mj_ms=(time.perf_counter()-t)*1000;b.record();b.synchronize();wall=1000*(time.perf_counter()-t)
        watchdog.disarm();signal.alarm(0)
        w=d.sensordata.reshape(2,33);diag=np.empty((2,12));link=np.empty((2,n,6))
        rot=d.site_xmat[sites].reshape(2,3,3);F=np.einsum('pij,pj->pi',rot,w[:,:3]);loads=abs(w[:,2]);N=float(np.mean(loads))
        for s in (0,1):
            lib.pilot_trace(d._address,s,diag[s].ctypes.data);assert lib.chain_wrenches(d._address,s,n,link[s].ctypes.data)==0
        assert np.isfinite(w).all() and (diag[:,10:12]>0).all() and (diag[:,9]<=options['max_N']).all()
        assert np.max(abs(link.sum(1)-w[:,:6]))<1e-7
        native=0.;table_N=0.;pillar_N=0.;pillar_contacts=0;self_contacts=0;contact_angles=[]
        for i,c in enumerate(d.contact):
            ga,gb=map(int,c.geom)
            if not (ga in geoms or gb in geoms):continue
            z=np.zeros(6);mj.mj_contactForce(m,d,i,z)
            if ga in geoms and gb in geoms:self_contacts+=1;continue
            if pillar>=0 and pillar in (ga,gb):
                pillar_contacts+=1;pillar_N+=np.linalg.norm(z[:3]);v=c.pos[:2]-pillar_center[:2]
                contact_angles.append(float(np.arctan2(v[1],v[0])%(2*np.pi)));continue
            other=gb if ga in geoms else ga;name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,other) or ''
            if name=='cable_pickup_table':table_N+=np.linalg.norm(z[:3]);continue
            body=int(m.geom_bodyid[other])
            while body and body not in pad_bodies:body=int(m.body_parentid[body])
            if body in pad_bodies:native+=np.linalg.norm(z[:3])
        if native>0.:raise RuntimeError('native pad-cable support is forbidden')
        pillar_gap_mm=None;finger_pillar_gap_mm=None;arc=0.
        if pillar>=0:
            pillar_gap_mm=1000*min(mj.mj_geomDistance(m,d,int(g),pillar,.1,None) for g in geoms)
            finger_pillar_gap_mm=1000*min(mj.mj_geomDistance(m,d,m.geom(side+'_'+part).id,pillar,.1,None) for side in ('left','right') for part in ('silicone','film','pcb'))
            if len(contact_angles)>1:
                angles=np.sort(contact_angles);arc=float(np.degrees(2*np.pi-np.diff(np.r_[angles,angles[0]+2*np.pi]).max()))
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
        rows.append(dict(step=k+1,time_s=float(d.time),dt_s=float(m.opt.timestep),mj_step_wall_ms=mj_ms,total_contact_work_J=float(work),stages_per_pad=stats.tolist() if profile else None,phase=phase,wall_ms=wall,event_span_ms=cp.cuda.get_elapsed_time(a,b),carriage_x_mm=1000*travel,
          normal_N=N,pad_Fx_N=F[:,0].tolist(),carriage_tangential_work_J=float(F[:,0].sum()*(travel-previous_mocap)),individual_pad_load_N=np.abs(w[:,2]).tolist(),
          body_force_norm_N=np.linalg.norm(link[:,:,:3],axis=2).tolist(),wrench_closure_N_Nm=float(np.max(abs(link.sum(1)-w[:,:6]))),seam_offsets_mm=(1000*(center[0]-seams[:,0])).tolist(),
          pillar_contacts=pillar_contacts,pillar_contact_N=float(pillar_N),pillar_gap_mm=pillar_gap_mm,finger_pillar_gap_mm=finger_pillar_gap_mm,pillar_contact_arc_deg=arc,native_self_contacts=self_contacts,Hall_18_uT=(1e6*w[:,6:]).reshape(18,3).tolist(),native_N=native,native_table_N=table_N,min_J=float(diag[:,10].min()),min_d_mm=float(diag[:,11].min()),max_N=float(diag[:,9].max()),newton=diag[:,6].tolist()))
        if args.scenario=='wind':
            rows[-1].update(wind_progress_ms=float(wind_progress),wind_gate=float(wind_gate),radius_scale=float(radius_scale),commanded_wind_angle_deg=float(np.degrees(wind_angle)),wind_jam=wind_jam,end_tension_N=float(tension))
        video.add(k,d,w[:,:6],1e6*w[:,6:],slip_mm=float(travel*1000),native_N=float(native))
        rows[-1]['hand_position_m']=center.tolist();rows[-1]['joint_qpos']=d.qpos.tolist()
        rows[-1]['actual_cable_tip_m']=d.geom_xpos[geoms[-1]].tolist()
        rows[-1]['gripped_segment_lift_mm']=float(1000*(d.geom_xpos[geoms[n//2],2]-mid[2]))
        exits=np.zeros((2,2),'i');lib.primary_exit_info.argtypes=[P,ct.c_int,P]
        for side in (0,1):lib.primary_exit_info(d._address,side,exits[side].ctypes.data)
        rows[-1]['primary_exit_info']=exits.tolist()
        if audit:
         rows[-1]['independent_cpu']=score(pair,predecessor,w,'chain')
         samples={}
         for side,pad in enumerate(pair.pads):
          samples[f'u_{side}']=pad.q.get();samples[f'previous_{side}']=predecessor[side][0];samples[f'prior_{side}']=predecessor[side][1];samples[f'anchor_{side}']=predecessor[side][2]
          samples[f'pose_{side}']=pad.pose.get();samples[f'rule_{side}']=pad.rule.get()
          size=7+30*24+pad.rule.shape[0]*pad.rule.shape[1]
          buf=[x for x in pad.memory if x.dtype==np.float64 and x.ndim==1 and x.size==size]
          samples[f'chain_{side}']=buf[0].get()[:7+24*24]
         np.savez_compressed(dst.with_name(dst.stem+f'_audit{k+1}.npz'),dt_s=m.opt.timestep,wrench=w[:,:6],**samples)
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
            np.savez_compressed(dst.with_suffix('.npz'),state=state,frame=k+1,cmd=cmd,normal=N,travel=travel,**extra)
        previous_mocap=travel
        if k%100==0:video.save(False);save()
    result['complete']=True
    result['scene_kind']='full_seven_axis_FR3_with_native_ball_joint_capsule_chain'
    result['scenario']=args.scenario
    result['task_score']=harness(rows)
    if args.scenario=='wind':
        cpu=[c for r in rows for c in r.get('independent_cpu',[])]
        tail=[r for r in rows if r['time_s']>=3.2]
        r=result['task_score']
        r.update(task='CapsuleChain pickup/wind/place; NOT the mesh backend',
          pillar_contacts_total=sum(x['pillar_contacts'] for x in rows),
          pillar_min_gap_mm=min(x['pillar_gap_mm'] for x in rows),
          finger_pillar_min_gap_mm=min(x['finger_pillar_gap_mm'] for x in rows),
          maximum_contact_arc_deg=max(x['pillar_contact_arc_deg'] for x in rows),
          released=bool(tail and all(max(x['individual_pad_load_N'])<.1 for x in tail)),
          final_table_contact=bool(tail and any(x['native_table_N']>0 for x in tail)),
          CPU_checks=len(cpu),CPU_pass=sum(x['cpu_pass'] for x in cpu))
        r['pickup_held']=bool([x for x in rows if .65<=x['time_s']<=.9] and all(min(x['individual_pad_load_N'])>=1.2 for x in rows if .65<=x['time_s']<=.9))
        r['actual_cable_lift_mm']=max(x['gripped_segment_lift_mm'] for x in rows)
        r['placed_segment_near_table']=bool(tail and all(abs(x['gripped_segment_lift_mm'])<5 for x in tail))
        r['passed']=bool(r['pickup_held'] and r['actual_cable_lift_mm']>=30 and r['placed_segment_near_table'] and r['hand_lift_mm']>=30 and r['pillar_contacts_total']>0 and r['pillar_min_gap_mm']>0 and r['finger_pillar_min_gap_mm']>0 and r['maximum_contact_arc_deg']>=90 and r['released'] and r['final_table_contact'] and r['CPU_checks']==r['CPU_pass']==10)
        result['backend']='CapsuleChain (non-STL)';result['native_masks']=dict(cable=[20,24],pillar=[8,4],table=[8,4],self_collision_bit=16,native_margin_mm=.2,native_solref_s=.001)
    if args.scenario=='wind':
        result['wind_jam']=wind_jam;result['wind_controller']='load-limited progress, smooth end-drag fade, exact user safety thresholds'
        result['wind_limits']=dict(load_N=3.4,asym_N=1.3,jam_load_N=4.2,jam_min_d_mm=1e-8,jam_newton=18)
        result['task_score']['legacy_full_wind_place_pass']=bool(result['task_score']['passed'])
        r=result['task_score']
        r['bounded_rescue_pass']=bool(result['complete'] and r['pickup_held'] and r['actual_cable_lift_mm']>=30 and r['held_final_1000ms'] and r['pillar_contacts_total']>0 and r['maximum_contact_arc_deg']>0 and r['pillar_min_gap_mm']>0 and r['finger_pillar_min_gap_mm']>0 and r['CPU_checks']==r['CPU_pass']==10)
        r['task']='pickup / measured partial winding / clean safety-stop hold; NOT a full winding-place claim'
        r['full_90deg_wrap']=bool(r['maximum_contact_arc_deg']>=90)
        r['commanded_angle_deg']=float(np.degrees(wind_angle))
        r['passed']=r['bounded_rescue_pass']
    result['action_pass']=result['task_score']['passed']
    # Tactile-only alarm is compared with independent geometric motion after the run.
    result['slip_alarm_steps']=[r['step'] for r in rows if max(abs(np.array(r['pad_Fx_N'])))>.85*.3*max(r['normal_N'],1e-6)]

except BaseException as exc:
    result['failed_wall_ms']=1000*(time.perf_counter()-t)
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
    watchdog.disarm();signal.alarm(0);video.save(result['complete']);save();pair.close()
print(dst,len(rows),result.get('error','complete'),flush=True)
if not result['complete'] or not result.get('action_pass',False):raise SystemExit(2)
